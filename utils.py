import torch
import numpy as np

def process_dataframe(df, maxlen=None):
    """
    Process a classification dataframe into per-object time series.

    For each unique object ID, extracts a chronologically ordered sequence of
    observations including timestamps, flux, and classification probabilities 
    across five classes, 2222–2226 (type Ia, Ib/c, II, Iax, and 91bg).

    Parameters
    ----------
    df: pd.DataFrame
        Input dataframe with columns: 'id', 'midpointtai'(timestamps), 'true_class',
        'prediction_class', 'probability', and 'flux'.
    maxlen: int, optional
        For truncation if needed 

    Returns
    -------
    dict
        With keys being object ID. Each value is a dict with:
          - 'true_label': int, true SN class
          - 'mjd': list of float, MJD
          - 'flux': list of float, observed flux
          - 'classifications': list of list, shape (T, 5), classification probabilities 
    """
    
    df_sorted = df.sort_values(['id', 'midpointtai'])
    
    # group by id and aggregate the true class and mjd info (sorted chronologically)
    id_info = df_sorted.groupby('id').agg({
        'true_class': 'first',
        'midpointtai': lambda x: sorted(x.unique())
    })
    
    # Get mjd values as list indexed by id for each object
    mjd_data = (df_sorted[df_sorted['prediction_class'] == 2222] 
                .groupby('id')['midpointtai'].apply(list)
                .reindex(id_info.index, fill_value=[]))
    
    # Get flux values for each id at each timepoint
    flux_data = (df_sorted[df_sorted['prediction_class'] == 2222]
                 .groupby('id')['flux'].apply(list)
                 .reindex(id_info.index, fill_value=[]))
    
    # Create probability matrix using pivot_table
    # Rows: grouped by 'id' and sorted by 'midpointtai' within group
    # Columns: different prediction classes, 2222-2226
    # Values: classification probabilities for each class
    prob_pivot = df_sorted.pivot_table(
        index=['id', 'midpointtai'], 
        columns='prediction_class', 
        values='probability', 
        fill_value=0.0,
        aggfunc='first' 
    )
    
    prob_pivot = prob_pivot[[c for c in range(2222, 2227) if c in prob_pivot.columns]]

    results = {}
    for id_val in id_info.index:
        true_label = id_info.loc[id_val, 'true_class'] # extract the true class 
        mjd_values = mjd_data[id_val] # get the mjd list
        flux_values = flux_data[id_val] # get the flux list
        timepoints = id_info.loc[id_val, 'midpointtai'] # get timepoints
        
        id_probs = prob_pivot.loc[id_val] # get the probability table at each time point across 5 classes
        probability_sequences = np.atleast_2d(id_probs.values).tolist()

        results[id_val] = {
            'true_label': true_label,
            'mjd': mjd_values[:maxlen],
            'flux': flux_values[:maxlen],
            'classifications': probability_sequences[:maxlen],
        }
    
    return results


def normalize_timestamps(timestamps, lengths):
    """
    Normalize existing timestamps to [0, 1] range for each object
    
    Args:
        timestamps: Tensor of shape (batch_size, seq_len) with actual timestamps in MJD
        lengths: List of actual sequence lengths
        
    Returns:
        normalized_timestamps: Tensor normalized to [0, 1] range per sequence
    """
    
    batch_size, seq_len = timestamps.shape
    normalized = torch.zeros_like(timestamps)
    
    for i in range(batch_size):
        actual_length = lengths[i]
        ts = timestamps[i, :actual_length] # no padding used
            
        if actual_length > 1:
            ts_min = ts.min()
            ts_max = ts.max()
            
            if ts_max > ts_min:
                normalized[i, :actual_length] = (ts - ts_min)/(ts_max - ts_min)
            else:
                normalized[i, :actual_length] = torch.linspace(0, 1, actual_length, device=ts.device)
        elif actual_length == 1:
            normalized[i, 0] = 0.0  
            
    return normalized

    
def normalize_timestamps_since_first(timestamps, lengths):
    """
    Normalize timestamps to [0, 1] range based on time elapsed since the first observation
    
    Args:
        timestamps: Tensor of shape (batch_size, seq_len) with actual timestamps in MJD
        lengths: List of actual sequence lengths
        
    Returns:
        normalized_timestamps: Tensor normalized to [0, 1] range per sequence
    """
    
    batch_size, seq_len = timestamps.shape
    normalized = torch.zeros_like(timestamps)
    
    for i in range(batch_size):
        actual_length = lengths[i]

        ts = timestamps[i, :actual_length]
            
        if actual_length > 1:  
            # to get time elapsed since first observation
            first_ts = ts[0]
            time_elapsed = ts - first_ts
                
            max_elapsed = time_elapsed.max()
            if max_elapsed > 0:
                normalized[i, :actual_length] = time_elapsed / max_elapsed
            else:
                normalized[i, :actual_length] = torch.linspace(0, 1, actual_length, device=ts.device)
                
        elif actual_length == 1:
            normalized[i, 0] = 0.0 
            
    return normalized

def compute_time_to_next(timestamps, lengths):
    """
    Compute the time to next observation for each sequence
    
    Args:
        timestamps: Tensor of shape (batch_size, seq_len) with actual timestamps
        lengths: List of actual sequence lengths
        
    Returns:
        time_to_next: Tensor of shape (batch_size, seq_len) with normalized time to next observation
    """
    
    batch_size, seq_len = timestamps.shape
    time_to_next = torch.zeros_like(timestamps)
    
    for i in range(batch_size):
        actual_length = lengths[i]
        if actual_length > 1:
            ts = timestamps[i, :actual_length] 
            
            # Compute time differences to next timestamps
            next_deltas = torch.zeros_like(ts)
            next_deltas[:-1] = ts[1:] - ts[:-1]  # t[i+1] - t[i]
            next_deltas[-1] = 0.0  # the very last timestamp
            
            if next_deltas.max() > next_deltas.min():
                delta_min = next_deltas.min()
                delta_max = next_deltas.max()
                next_deltas_normalized = (next_deltas - delta_min)/(delta_max - delta_min)
            else:
                next_deltas_normalized = torch.full_like(next_deltas, 0.5)
            
            time_to_next[i, :actual_length] = next_deltas_normalized
            
        elif actual_length == 1:
            time_to_next[i, 0] = 0.0  
            
    return time_to_next

def compute_time_deltas(timestamps, lengths):
    """
    Compute time since previous timestamp (time deltas) for each sequence
    
    Args:
        timestamps: Tensor of shape (batch_size, seq_len) with actual timestamps
        lengths: List of actual sequence lengths
        
    Returns:
        time_deltas: Tensor of shape (batch_size, seq_len) with normalized time deltas
    """
    
    batch_size, seq_len = timestamps.shape
    time_deltas = torch.zeros_like(timestamps)
    
    for i in range(batch_size):
        actual_length = lengths[i]
        if actual_length > 1:
            ts = timestamps[i, :actual_length] 
            
            # Compute time differences between consecutive timestamps
            deltas = torch.zeros_like(ts)
            deltas[0] = 0.0  # the very first timestamp
            deltas[1:] = ts[1:] - ts[:-1]  # t[i] - t[i-1]
            
            if deltas.max() > deltas.min():
                delta_min = deltas.min()
                delta_max = deltas.max()
                deltas_normalized = (deltas - delta_min) / (delta_max - delta_min)
            else:
                deltas_normalized = torch.full_like(deltas, 0.5)
            
            time_deltas[i, :actual_length] = deltas_normalized
            
        elif actual_length == 1:
            time_deltas[i, 0] = 0.0  
            
    return time_deltas






