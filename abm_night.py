import pandas as pd
import geopandas as gpd
import numpy as np
import osmnx as ox
import networkx as nx
from shapely.geometry import Point
from sklearn.cluster import DBSCAN
import os

# Set environment variable to prevent potential multi-threading issues with scikit-learn
os.environ['OMP_NUM_THREADS'] = '1'

# =============================================================================
# --- 1. Helper & Core Logic Functions ---
# =============================================================================

def calculate_penalized_travel_time(G, start_coords, end_coords, penalty_seconds=20):
    """Calculates shortest path travel time, penalizing stop signs/signals."""
    # This function copies the graph. For better performance on very large simulations,
    # you could pre-penalize the graph once.
    G_penalized = G.copy()
    if penalty_seconds > 0:
        nodes = ox.graph_to_gdfs(G_penalized, edges=False)
        target_node_ids = set(nodes[nodes["highway"].isin(["stop", "traffic_signals"])].index)
        for u, v, data in G_penalized.edges(data=True):
            if v in target_node_ids:
                data["travel_time"] += penalty_seconds
    try:
        orig_node = ox.nearest_nodes(G_penalized, Y=start_coords[0], X=start_coords[1])
        dest_node = ox.nearest_nodes(G_penalized, Y=end_coords[0], X=end_coords[1])
        travel_time_seconds = nx.shortest_path_length(
            G_penalized, source=orig_node, target=dest_node, weight='travel_time'
        )
        return travel_time_seconds / 60 # Return minutes
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        # Fallback for disconnected points: estimate with straight-line distance
        dist_km = ox.distance.great_circle(start_coords[0], start_coords[1], end_coords[0], end_coords[1]) / 1000
        return dist_km * 1.5 # Assumes ~40km/h travel speed


def assign_crews_to_feeder_clusters(final_df, G, num_crews, target_clusters):
    """
    Performs network-based clustering on feeder centroids and assigns crews to clusters.

    Returns:
        - The original outage DataFrame with a 'crew_assigned' column.
        - The feeder-level GeoDataFrame with cluster info.
    """
    print("Step 1: Aggregating outages into feeder-level jobs...")
    feeder_gdf = final_df.dissolve(by='feeder_seq', aggfunc={'Customers': 'sum', 'PR':'mean'})
    feeder_gdf = feeder_gdf.rename(columns={'Customers': 'total_customers'})
    feeder_gdf['geometry'] = feeder_gdf.geometry.centroid
    feeder_gdf['PR'] = np.round(feeder_gdf['PR'])
    feeder_gdf['nn'] = ox.nearest_nodes(G, X=feeder_gdf.geometry.x, Y=feeder_gdf.geometry.y)

    print("Step 2: Calculating network distance matrix for feeders...")
    def network_distance_matrix(u, G, vs):
        dists = []
        for v in vs:
            try:
                dist = nx.shortest_path_length(G, source=u, target=v, weight='length')
                dists.append(dist)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                dists.append(999999999)  # Large value for disconnected nodes
        return pd.Series(dists, index=vs)
    
    nodes_unique = pd.Series(feeder_gdf['nn'].unique())
    nodes_unique.index = nodes_unique.values
    node_dm = nodes_unique.apply(network_distance_matrix, G=G, vs=nodes_unique)
    node_dm = node_dm.astype(int)
    ndm = node_dm.reindex(index=feeder_gdf['nn'], columns=feeder_gdf['nn'])

    print("Step 3: Clustering feeders and merging to target...")
    initial_db = DBSCAN(eps=5000, min_samples=1, metric='precomputed')
    feeder_gdf['cluster'] = initial_db.fit_predict(ndm)

    cluster_labels = feeder_gdf['cluster'][feeder_gdf['cluster'] != -1].unique()
    current_clusters = len(cluster_labels)
    
    # --- Start of Modified Logic ---
    while current_clusters > target_clusters:
        # Calculate the size of each cluster
        cluster_metrics = []
        for label in cluster_labels:
            mask = feeder_gdf['cluster'] == label
            cluster_metrics.append({
                'label': label,
                'size': mask.sum()
            })
        metrics_df = pd.DataFrame(cluster_metrics)
        
        # Find the minimum size
        min_size = metrics_df['size'].min()
        smallest_clusters_df = metrics_df[metrics_df['size'] == min_size]
        
        # If there's only one cluster of the smallest size, select it
        if len(smallest_clusters_df) == 1:
            source_label = smallest_clusters_df.iloc[0]['label']
        else:
            # If multiple clusters have the same smallest size, find which one is closest to any other cluster
            merge_candidates = []
            for label_candidate in smallest_clusters_df['label']:
                source_nodes = feeder_gdf.loc[feeder_gdf['cluster'] == label_candidate, 'nn'].unique()
                other_nodes = feeder_gdf.loc[feeder_gdf['cluster'] != label_candidate, 'nn'].unique()
                
                if len(other_nodes) == 0: continue # Should not happen if current_clusters > 1
                
                sub_matrix = ndm.loc[source_nodes, other_nodes]
                min_distance = sub_matrix.min().min() # The single shortest distance
                merge_candidates.append({'label': label_candidate, 'min_dist': min_distance})
            
            # Select the candidate with the minimum distance to its nearest neighbor
            candidates_df = pd.DataFrame(merge_candidates).sort_values(by='min_dist')
            source_label = candidates_df.iloc[0]['label']
            
        # Now that the source cluster is determined, find its closest neighboring cluster to merge into
        source_nodes = feeder_gdf.loc[feeder_gdf['cluster'] == source_label, 'nn'].unique()
        other_nodes = feeder_gdf.loc[feeder_gdf['cluster'] != source_label, 'nn'].unique()
        
        sub_matrix = ndm.loc[source_nodes, other_nodes]
        closest_node_id = sub_matrix.min(axis=0).idxmin() # Node in another cluster that is closest
        target_label = feeder_gdf.loc[feeder_gdf['nn'] == closest_node_id, 'cluster'].iloc[0]
        
        # Merge the source cluster into the target cluster
        feeder_gdf.loc[feeder_gdf['cluster'] == source_label, 'cluster'] = target_label
        
        # Update loop variables
        cluster_labels = feeder_gdf['cluster'][feeder_gdf['cluster'] != -1].unique()
        current_clusters = len(cluster_labels)
    # --- End of Modified Logic ---

    print(f"Final feeder cluster count: {current_clusters}")
    
    print("Step 4: Assigning crews to feeder clusters...")
    outages_with_crews = final_df.copy()
    outages_with_crews['crew_assigned'] = None
    
    crews = [f"Crew_{i+1}" for i in range(num_crews)]
    cluster_ids = sorted(feeder_gdf['cluster'].unique())
    
    # Assign crews to clusters sequentially
    cluster_to_crew_map = {cluster_id: crews[i % num_crews] for i, cluster_id in enumerate(cluster_ids)}
    feeder_gdf['crew_assigned'] = feeder_gdf['cluster'].map(cluster_to_crew_map)
    
    # Map the feeder-level crew assignment back to the individual outages
    feeder_crew_map = feeder_gdf['crew_assigned']
    outages_with_crews['crew_assigned'] = outages_with_crews['feeder_seq'].map(feeder_crew_map)

    return outages_with_crews, feeder_gdf

# =============================================================================
# --- 2. The Main Simulation Class ---
# =============================================================================

# =============================================================================
# --- 2. The Main Simulation Class (Modified) ---
# =============================================================================

class OutageSimulation:
    def __init__(self, outage_gdf, num_crews, graph, crews_work_at_night=True, share_crew=False, night_crew_ids=None):
        """
        Initializes the outage simulation.

        Args:
            outage_gdf (GeoDataFrame): GeoDataFrame containing outage data.
            num_crews (int): The number of crews available for repairs.
            graph (networkx.MultiDiGraph): The road network graph from OSMnx.
            crews_work_at_night (bool): If False, crews will stop working at night.
            share_crew (bool): If True, free crews can take nearby jobs from other crews' queues.
        """
        self.outages = outage_gdf.copy()
        # Convert start_time to datetime if it isn't already
        if not pd.api.types.is_datetime64_any_dtype(self.outages['start_time']):
            self.outages['start_time'] = pd.to_datetime(self.outages['start_time'])
        self.num_crews = num_crews
        self.graph = graph
        self.crews_work_at_night = crews_work_at_night
        self.share_crew = share_crew # <-- New parameter
        self.night_crew_ids = night_crew_ids
        self.feeder_data = None

        # Initialize simulation state columns
        self.outages['status'] = 'pending'
        self.outages['assigned_crew_id'] = None
        self.outages['crew_priority_order'] = pd.NA
        self.outages['estimated_end_time'] = pd.NaT

        start_time_col = pd.to_datetime(self.outages['start_time'])
        source_tz = start_time_col.dt.tz
        self.outages['estimated_end_time'] = pd.to_datetime(self.outages['estimated_end_time'], utc=True)
        if source_tz:
            self.outages['estimated_end_time'] = self.outages['estimated_end_time'].dt.tz_convert(source_tz)

        # Initialize crew states
        self.crews = pd.DataFrame({
            'crew_id': [f"Crew_{i+1}" for i in range(num_crews)],
            'status': 'free', # free, repairing, off-duty
            'current_lat': np.nan,
            'current_lng': np.nan,
            'free_at_time': pd.NaT,
            'jobs_completed_on_feeder': 0,
            'current_feeder_seq': None,
            'last_job_idx': pd.NA
        })
        self.log = []
        if source_tz:
            self.crews['free_at_time'] = pd.to_datetime(self.crews['free_at_time'], utc=True).dt.tz_convert(source_tz)

    def _works_at_night(self, crew_id):
        """Determine if a specific crew works at night.

        crew_id is a string like 'Crew_1'. night_crew_ids contains integers
        representing crew indices (0-based). We extract the crew number
        (1-based) from the ID and check if (crew_num-1) is in night_crew_ids.
        """
        if self.night_crew_ids is None:
            return self.crews_work_at_night
        # Extract crew number from 'Crew_N' string
        try:
            crew_num = int(str(crew_id).split('_')[1]) - 1  # 0-based
        except (ValueError, IndexError):
            # Fallback: treat as index directly
            crew_num = int(crew_id)
        return crew_num in self.night_crew_ids

    def run(self):
        """Runs the entire outage recovery simulation."""
        T0 = pd.to_datetime(self.outages['start_time']).min()
        self.current_time = T0
        self.log_event(f"Simulation starts at {T0}")
        if self.share_crew:
             self.log_event("Crew sharing is ENABLED.")
        
        # Initial assignment based on feeder clustering
        self.outages, self.feeder_data = assign_crews_to_feeder_clusters(
            self.outages, self.graph, self.num_crews, self.num_crews
        )
        
        # Main Simulation Loop
        while not self.outages['status'].eq('repaired').all():
            
            # --- Event: New Outages Become Active ---
            newly_active_mask = (self.outages['start_time'] <= self.current_time) & (self.outages['status'] == 'pending')
            if newly_active_mask.any():
                self.outages.loc[newly_active_mask, 'status'] = 'active'
                self.log_event(f"{newly_active_mask.sum()} new outage(s) became active.")
                self._assign_newly_active_unassigned_outages()

            # --- Event: A Crew Finishes a Job ---
            finished_crews_mask = (self.crews['free_at_time'].notna()) & (self.crews['free_at_time'] <= self.current_time)
            for idx, crew in self.crews[finished_crews_mask].iterrows():
                self._handle_finished_job(idx)

            # --- Decision Making for All Currently Free Crews ---
            free_crews_mask = self.crews['status'] == 'free'
            for idx, crew in self.crews[free_crews_mask].iterrows():
                self._make_decision_for_crew(idx)

            # --- Advance Time to the Next Event ---
            if self.outages['status'].eq('repaired').all():
                self.log_event("All outages repaired. Simulation ending.")
                break

            next_finish_time = self.crews['free_at_time'].min()
            next_outage_time = self.outages[self.outages['status'] == 'pending']['start_time'].min()
            
            next_morning_event = pd.NaT
            # Only skip to morning if NO crews work at night
            if (self.night_crew_ids is None and not self.crews_work_at_night) or self.night_crew_ids == set():
                next_7am = (self.current_time.normalize() + pd.Timedelta(days=1, hours=7))
                if self.current_time.hour >= 21 or self.current_time.hour < 7:
                        next_7am = self.current_time.normalize() + pd.Timedelta(hours=7)
                        if next_7am <= self.current_time:
                            next_7am += pd.Timedelta(days=1)
                
                if pd.isna(next_finish_time) or next_7am < next_finish_time:
                    next_morning_event = next_7am

            all_next_events = [next_finish_time, next_outage_time, next_morning_event]
            next_event_time = min((t for t in all_next_events if pd.notna(t)), default=pd.NaT)

            if pd.isna(next_event_time):
                self.log_event("No more events. Ending simulation.")
                break
            
            self.current_time = next_event_time
            self.log_event(f"Time advances to {self.current_time}")

    def _handle_finished_job(self, crew_idx):
        """Logic for when a crew's task is completed."""
        crew = self.crews.loc[crew_idx].copy()
        self.crews.loc[crew_idx, 'status'] = 'free'
        self.crews.loc[crew_idx, 'free_at_time'] = pd.NaT
        self.crews.loc[crew_idx, 'jobs_completed_on_feeder'] += 1
        
        finished_job_idx = self.crews.loc[crew_idx, 'last_job_idx']
        if pd.notna(finished_job_idx):
            finished_job_loc = self.outages.loc[finished_job_idx]
            self.crews.loc[crew_idx, 'current_lat'] = finished_job_loc['lat']
            self.crews.loc[crew_idx, 'current_lng'] = finished_job_loc['lng']
        
        self.log_event(f"{crew['crew_id']} finished outage {finished_job_idx} and is now free.")
        
        if not self._works_at_night(crew['crew_id']) and (self.current_time.hour >= 22 or self.current_time.hour < 7):
            next_morning = self.current_time.normalize() + pd.Timedelta(days=1, hours=7)
            self.crews.loc[crew_idx, 'status'] = 'off-duty'
            self.crews.loc[crew_idx, 'free_at_time'] = next_morning
            self.log_event(f"{crew['crew_id']} goes off-duty. Will be free at {next_morning}.")

    def _make_decision_for_crew(self, crew_idx):
        """A single free crew decides what to do next, potentially taking jobs from others."""
        crew = self.crews.loc[crew_idx]
        
        if not self._works_at_night(crew['crew_id']) and (self.current_time.hour >= 22 or self.current_time.hour < 7):
            return

        # --- MODIFIED LOGIC START ---
        # Step 1: Try to find a job in the crew's own assigned queue first.
        next_job_idx = self._find_next_job_for_crew(crew)
        
        # Step 2: If no job is found and crew sharing is enabled, look for other nearby jobs.
        if pd.isna(next_job_idx) and self.share_crew:
            if pd.notna(crew['current_lat']): # Crew must have a location to calculate distance
                # Find all active jobs not assigned to this crew
                other_jobs_mask = (self.outages['status'] == 'active') & (self.outages['crew_assigned'] != crew['crew_id'])
                if other_jobs_mask.any():
                    other_active_jobs = self.outages[other_jobs_mask]
                    
                    # Calculate distances to all of them
                    distances_m = ox.distance.great_circle(
                        crew['current_lat'], crew['current_lng'],
                        other_active_jobs['lat'], other_active_jobs['lng']
                    )
                    
                    # Filter for jobs within 100km (100,000 meters)
                    nearby_jobs = distances_m[distances_m <= 100000]
                    
                    if not nearby_jobs.empty:
                        # Find the index of the closest nearby job
                        closest_job_idx = nearby_jobs.idxmin()
                        self.log_event(f"{crew['crew_id']} is free and taking nearby job {closest_job_idx} from another crew's queue.")
                        next_job_idx = closest_job_idx

        # --- MODIFIED LOGIC END ---
        
        if pd.isna(next_job_idx):
            return # No work to do, either assigned or shared

        job = self.outages.loc[next_job_idx]
        job_feeder_seq = job['feeder_seq']

        if crew['current_feeder_seq'] != job_feeder_seq:
            self.crews.loc[crew_idx, 'current_feeder_seq'] = job_feeder_seq
        
        current_job_number_on_feeder = self.crews.loc[crew_idx, 'jobs_completed_on_feeder'] + 1
        self.outages.loc[next_job_idx, 'crew_priority_order'] = current_job_number_on_feeder
        
        # --- Calculate Arrival Time with PR Delays ---
        feeder_pr = self.feeder_data.loc[job_feeder_seq, 'PR']
        arrival_delay_min = 0
        is_first_job_on_feeder = (current_job_number_on_feeder == 1)

        if is_first_job_on_feeder:
            if feeder_pr == 1:
                if not self._works_at_night(crew['crew_id']):
                    arrival_delay_min = np.random.uniform(3, 4) * 60
                else:
                    arrival_delay_min = 0
                self.log_event(f"Feeder {job_feeder_seq} has PR=1. Applying initial delay of {arrival_delay_min:.0f} min.")
            elif feeder_pr == 2:
                arrival_delay_min = np.random.uniform(22, 23) * 60
                self.log_event(f"Feeder {job_feeder_seq} has PR=2. Applying initial delay of {arrival_delay_min:.0f} min.")
        
        if pd.isna(crew['current_lat']):
            travel_time_min = np.random.uniform(80, 100)
            self.log_event(f"{crew['crew_id']} gets first assignment. Mobilization time: {travel_time_min:.0f} min.")
        else:
            start_coords = (crew['current_lat'], crew['current_lng'])
            end_coords = (job['lat'], job['lng'])
            travel_time_min = calculate_penalized_travel_time(self.graph, start_coords, end_coords)

        repair_time_min = np.random.uniform(20, 100)
        
        arrival_timestamp = self.current_time + pd.to_timedelta(arrival_delay_min + travel_time_min, unit='m')
        end_time = arrival_timestamp + pd.to_timedelta(repair_time_min, unit='m')

        # Update crew and outage states
        self.crews.loc[crew_idx, 'status'] = 'repairing'
        self.crews.loc[crew_idx, 'free_at_time'] = end_time
        self.crews.loc[crew_idx, 'last_job_idx'] = next_job_idx
        
        self.outages.loc[next_job_idx, 'status'] = 'repaired'
        # Important: The assigned_crew_id is now the crew that actually performs the work
        self.outages.loc[next_job_idx, 'assigned_crew_id'] = crew['crew_id']
        self.outages.loc[next_job_idx, 'estimated_end_time'] = end_time
        
        self.log_event(f"{crew['crew_id']} dispatched to outage {next_job_idx}. ETR: {end_time.round('T')}")

    def _find_next_job_for_crew(self, crew):
        """Finds the best job for a crew from its designated work queue."""
        crew_work_mask = (self.outages['crew_assigned'] == crew['crew_id']) & (self.outages['status'] == 'active')
        if not crew_work_mask.any():
            return pd.NA

        tasks = self.outages[crew_work_mask].copy()
        
        if crew['current_feeder_seq']:
            current_feeder_tasks = tasks[tasks['feeder_seq'] == crew['current_feeder_seq']]
            if not current_feeder_tasks.empty:
                tasks = current_feeder_tasks

        device_map = {'Substation': 0, 'OCB': 1, 'RECLOSER': 2}
        tasks['device_priority'] = tasks['Device'].map(device_map).fillna(3)
        tasks = tasks.sort_values(by=['device_priority', 'Customers'], ascending=[True, False])
        
        high_priority_tasks = tasks[tasks['device_priority'] < 3]
        low_priority_tasks = tasks[tasks['device_priority'] == 3]

        if not high_priority_tasks.empty:
            return high_priority_tasks.index[0]
        
        if not low_priority_tasks.empty:
            if pd.isna(crew['current_lat']):
                return low_priority_tasks.index[0]
            else:
                distances = ox.distance.great_circle(
                    crew['current_lat'], crew['current_lng'],
                    low_priority_tasks['lat'], low_priority_tasks['lng']
                )
                return distances.idxmin()

        return pd.NA

    def _assign_newly_active_unassigned_outages(self):
        """Dynamically assigns crews to outages on feeders that have no crew assigned."""
        unassigned_mask = (self.outages['status'] == 'active') & (self.outages['crew_assigned'].isna())
        if not unassigned_mask.any():
            return

        assigned_outages = self.outages.dropna(subset=['crew_assigned'])
        feeder_to_crew_map = assigned_outages.drop_duplicates(subset='feeder_seq').set_index('feeder_seq')['crew_assigned']

        outages_to_assign = self.outages[unassigned_mask]

        for feeder_seq, group in outages_to_assign.groupby('feeder_seq'):
            if feeder_seq in feeder_to_crew_map.index:
                assigned_crew_id = feeder_to_crew_map[feeder_seq]
                self.outages.loc[group.index, 'crew_assigned'] = assigned_crew_id
                self.log_event(f"Feeder {feeder_seq} is unassigned. Re-assigning to previous crew: {assigned_crew_id}.")
                continue

            self.log_event(f"Feeder {feeder_seq} is new. Finding closest available crew...")
            representative_outage = group.sort_values('Customers', ascending=False).iloc[0]

            min_dist = float('inf')
            best_crew_idx = None
            
            for idx, crew in self.crews.iterrows():
                if pd.isna(crew['current_lat']):
                    continue
                
                dist = ox.distance.great_circle(
                    crew['current_lat'], crew['current_lng'],
                    representative_outage['lat'], representative_outage['lng']
                )
                
                if dist < min_dist:
                    min_dist = dist
                    best_crew_idx = idx
            
            if best_crew_idx is not None:
                assigned_crew_id = self.crews.loc[best_crew_idx, 'crew_id']
                self.outages.loc[group.index, 'crew_assigned'] = assigned_crew_id
                self.log_event(f"Dynamically assigned new Feeder {feeder_seq} to closest crew: {assigned_crew_id}.")
            else:
                self.log_event(f"No crews with a location could be found for new Feeder {feeder_seq}.")

    def log_event(self, message):
        self.log.append(f"[{self.current_time.round('T')}] {message}")