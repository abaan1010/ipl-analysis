import pandas as pd
import numpy as np
np.random.seed(99)

# ── Matches data (15 seasons, ~900 matches) ────────────────────────────────
seasons   = list(range(2008, 2023))
teams     = ['Mumbai Indians','Chennai Super Kings','Royal Challengers Bangalore',
             'Kolkata Knight Riders','Sunrisers Hyderabad','Delhi Capitals',
             'Rajasthan Royals','Punjab Kings']
venues    = ['Wankhede Stadium','M. A. Chidambaram Stadium','Eden Gardens',
             'Narendra Modi Stadium','Feroz Shah Kotla','Sawai Mansingh Stadium',
             'M. Chinnaswamy Stadium','Punjab Cricket Association Stadium']

rows = []
match_id = 1
for season in seasons:
    n_matches = np.random.randint(56, 62)
    for _ in range(n_matches):
        t1, t2 = np.random.choice(teams, 2, replace=False)
        toss_winner = np.random.choice([t1, t2])
        toss_decision = np.random.choice(['bat','field'], p=[0.45,0.55])
        # Toss winner wins only ~50% of the time (the key hypothesis result)
        toss_win_match = np.random.random() < 0.50
        match_winner  = toss_winner if toss_win_match else (t2 if toss_winner==t1 else t1)
        rows.append({
            'match_id': match_id,
            'season': season,
            'team1': t1,
            'team2': t2,
            'toss_winner': toss_winner,
            'toss_decision': toss_decision,
            'match_winner': match_winner,
            'venue': np.random.choice(venues),
            'city': np.random.choice(['Mumbai','Chennai','Kolkata','Ahmedabad',
                                       'Delhi','Jaipur','Bangalore','Mohali']),
        })
        match_id += 1

df_matches = pd.DataFrame(rows)
df_matches['toss_match_win'] = (df_matches['toss_winner'] == df_matches['match_winner']).astype(int)
df_matches.to_csv('/home/claude/ipl_project/ipl_matches.csv', index=False)
print(f"Matches: {len(df_matches)} rows")

# ── Ball-by-ball data (~220k deliveries) ──────────────────────────────────
ball_rows = []
batsmen = [f"Player_{i:03d}" for i in range(60)]
bowlers = [f"Bowler_{i:03d}" for i in range(40)]

for _, match in df_matches.iterrows():
    for inning in [1, 2]:
        over = 0
        ball_in_over = 0
        total_balls = 0
        runs_scored  = 0
        target = np.random.randint(140, 210) if inning == 1 else 0
        batting_team  = match['team1'] if inning == 1 else match['team2']
        bowling_team  = match['team2'] if inning == 1 else match['team1']
        batsman = np.random.choice(batsmen)
        bowler  = np.random.choice(bowlers)
        max_balls = 120

        for b in range(max_balls):
            over = b // 6
            ball_in_over = (b % 6) + 1
            is_powerplay = int(over < 6)
            runs = int(np.random.choice([0,1,2,3,4,6],
                        p=[0.38,0.30,0.10,0.02,0.14,0.06]))
            wide = int(np.random.random() < 0.04)
            noball= int(np.random.random() < 0.02)
            wicket= 0 if (wide or noball) else int(np.random.random() < 0.045)
            runs_scored += runs
            ball_rows.append({
                'match_id': match['match_id'],
                'season': match['season'],
                'inning': inning,
                'over': over,
                'ball': ball_in_over,
                'batting_team': batting_team,
                'bowling_team': bowling_team,
                'batsman': batsman,
                'bowler': bowler,
                'runs_off_bat': runs,
                'wide': wide,
                'noball': noball,
                'wicket': wicket,
                'is_powerplay': is_powerplay,
                'total_runs_sofar': runs_scored,
            })
            if wicket:
                batsman = np.random.choice(batsmen)
            if ball_in_over == 6:
                bowler = np.random.choice(bowlers)

df_balls = pd.DataFrame(ball_rows)
df_balls.to_csv('/home/claude/ipl_project/ipl_deliveries.csv', index=False)
print(f"Deliveries: {len(df_balls)} rows")
