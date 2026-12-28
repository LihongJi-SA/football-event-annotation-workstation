from .interpolation import calculate_distance


def merge_player_tracks(df, team_mapping, fps, debug: bool = False):
    goal_keeper_cols = [x for x in df.columns if "Goalkeeper" in x and "video" in x]
    goal_keeper_ids = [x.split("_")[1] for x in goal_keeper_cols]
    for id in goal_keeper_ids:
        player_col = f"Player_{id}"
        player_col_video = f"Player_{id}_video"
        goal_keeper_col = f"Goalkeeper_{id}"
        goal_keeper_col_video = f"Goalkeeper_{id}_video"
        if player_col in df.columns and player_col_video in df.columns:
            df[goal_keeper_col] = df[player_col].combine_first(df[goal_keeper_col])
            df[goal_keeper_col_video] = df[player_col_video].combine_first(df[goal_keeper_col_video])
            df.drop(columns=[player_col, player_col_video], inplace=True)

    cols = [x for x in df.columns if "Ball" not in x and "video" in x]
    temporal_threshold = int(fps * 1.1)

    player_video_cols = [x for x in cols if "Player" in x and "video" in x]
    goalkeeper_video_cols = [x for x in cols if "Goalkeeper" in x and "video" in x]
    valid_bounds = {
        col: (df[col].first_valid_index(), df[col].last_valid_index()) for col in cols
    }

    to_merge = []

    for col in cols:
        if "Player" in col:
            candidate_cols = player_video_cols
        elif "Goalkeeper" in col:
            candidate_cols = goalkeeper_video_cols
        else:
            print("(Should not see this): Error in column name:", col)
            continue

        first_valid_index_col, last_valid_index_col = valid_bounds[col]
        for candidate in candidate_cols:
            if col == candidate:
                continue
            first_valid_index_candidate, last_valid_index_candidate = valid_bounds[candidate]

            if (
                last_valid_index_col is not None
                and first_valid_index_candidate is not None
                and (
                    last_valid_index_col >= first_valid_index_candidate
                    or last_valid_index_candidate >= first_valid_index_col
                )
            ):
                continue

            if first_valid_index_candidate < first_valid_index_col:
                first_valid_index = first_valid_index_col
                first_valid_val = df[col].loc[first_valid_index]
                last_valid_index = last_valid_index_candidate
                last_valid_val = df[candidate].loc[last_valid_index]
            else:
                first_valid_index = first_valid_index_candidate
                first_valid_val = df[candidate].loc[first_valid_index]
                last_valid_index = last_valid_index_col
                last_valid_val = df[col].loc[last_valid_index]

            if last_valid_index is None or first_valid_index is None:
                continue
            if abs(last_valid_index - first_valid_index) > temporal_threshold:
                continue

            threshold = abs(last_valid_index - first_valid_index) * 10

            dist = calculate_distance(last_valid_val, first_valid_val)
            if dist > threshold:
                continue

            id = col.split("_")[1]
            id = int(id)
            candidate_id = candidate.split("_")[1]
            candidate_id = int(candidate_id)

            if id in team_mapping and candidate_id in team_mapping:
                if team_mapping[id] != team_mapping[candidate_id]:
                    continue

            to_merge.append((col, candidate))
    merge_real = []
    for a, b in to_merge:
        merge_real.append((a.replace("_video", ""), b.replace("_video", "")))

    to_merge.extend(merge_real)
    merged_cols = {}
    if debug:
        print(f"Merging {len(to_merge)} columns")
        print("To Merge:", to_merge)

    def find_root(col):
        while col in merged_cols:
            col = merged_cols[col]
        return col

    for col, candidate in to_merge:
        root_col = find_root(col)
        root_candidate = find_root(candidate)

        if root_col != root_candidate:
            df[root_col] = df[root_col].combine_first(df[root_candidate])
            df.drop(columns=[root_candidate], inplace=True)
            merged_cols[root_candidate] = root_col

    return df
