import pandas as pd
import numpy as np

def derive_mp_counts_from_candidates(candidates_file):
    """
    Derive MP counts for each constituency from candidate results by counting
    the number of candidates in each team (for GRCs) or 1 for SMCs.
    
    For GRCs, candidates are listed as a team separated by " | " in the 'candidates' column.
    The number of MPs equals the number of candidates in the winning team (or any team, as all
    teams in a GRC must have the same size).
    
    Returns:
        DataFrame with columns: year, constituency, constituency_type, mps, has_warning
        has_warning=True indicates GRC rows where MP count could not be properly derived
    """
    df = pd.read_csv(candidates_file)
    
    mp_counts = []
    warnings = []
    
    for _, row in df.iterrows():
        year = row['year']
        constituency = row['constituency']
        const_type = row['constituency_type']
        candidates = row['candidates']
        has_warning = False
        
        if const_type == 'SMC':
            mps = 1
        elif const_type == 'GRC':
            if pd.notna(candidates) and '|' in str(candidates):
                candidate_list = str(candidates).split('|')
                mps = len(candidate_list)
            else:
                mps = 1
                has_warning = True
                warnings.append(f"{year} - {constituency}: GRC missing '|' delimiter in candidates field, defaulted to 1 MP")
        else:
            mps = 1
        
        mp_counts.append({
            'year': year,
            'constituency': constituency,
            'constituency_type': const_type,
            'mps': mps,
            'has_warning': has_warning
        })
    
    mp_df = pd.DataFrame(mp_counts).drop_duplicates(subset=['year', 'constituency'])
    
    if warnings:
        mp_df.attrs['warnings'] = warnings
    
    return mp_df

def merge_electoral_data_with_mp_counts(electors_file, candidates_file):
    """
    Merge elector counts with derived MP counts
    """
    electors_df = pd.read_csv(electors_file)
    electors_df.columns = ['year', 'constituency', 'registered_electors', 'rejected_votes', 'spoilt_ballots']
    
    mp_df = derive_mp_counts_from_candidates(candidates_file)
    
    merged_df = electors_df.merge(
        mp_df[['year', 'constituency', 'mps', 'constituency_type']], 
        on=['year', 'constituency'], 
        how='left'
    )
    
    merged_df['mps'] = merged_df['mps'].fillna(1).astype(int)
    merged_df['constituency_type'] = merged_df['constituency_type'].fillna('na')
    
    return merged_df
