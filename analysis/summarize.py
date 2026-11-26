"""Study metrics per session, per day and per policy.

  pixi run summarize                 # all sessions under data/sessions
  pixi run summarize --dir other/    # another folder

Metrics (study design, slide "Goals, metrics and tests"):
  response_rate        engaged after greeting / executed greetings   (H1)
  engagements_per_h    tracks that engaged (greeted or not) per hour  (vs baseline)
  daily response_rate  within each phase, day by day                  (H2, habituation)
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def load(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        tracks = pd.read_csv(d / "tracks.csv") if (d / "tracks.csv").stat().st_size else pd.DataFrame()
        start = pd.Timestamp(meta["start"])
        end = pd.Timestamp(meta.get("end", meta["start"]))
        hours = max((end - start).total_seconds() / 3600.0, 1e-9)
        greeted = tracks[tracks["greeted"] == True] if len(tracks) else tracks  # noqa: E712
        rows.append(
            dict(
                session=d.name,
                policy=meta["policy"],
                date=start.date(),
                start=start,
                hours=round(hours, 3),
                note=meta.get("note", ""),
                tracks=len(tracks),
                greetings=len(greeted),
                responses=int(greeted["engaged_after_greeting"].sum()) if len(greeted) else 0,
                engagements=int(tracks["engaged"].sum()) if len(tracks) else 0,
                shadow_greetings=int(tracks["shadow_greet"].sum()) if len(tracks) else 0,
                median_latency_s=greeted["response_latency"].median() if len(greeted) else None,
            )
        )
    return pd.DataFrame(rows)


def add_rates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["response_rate"] = (df["responses"] / df["greetings"]).where(df["greetings"] > 0)
    df["engagements_per_h"] = df["engagements"] / df["hours"]
    df["tracks_per_h"] = df["tracks"] / df["hours"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/sessions")
    args = ap.parse_args()
    root = Path(args.dir)
    if not root.exists():
        raise SystemExit(f"No sessions in {root}. Run the pipeline first.")
    s = load(root)
    if s.empty:
        raise SystemExit(f"No sessions in {root}.")
    cols = ["tracks", "greetings", "responses", "engagements", "shadow_greetings", "hours"]
    sessions = add_rates(s)
    daily = add_rates(s.groupby(["policy", "date"], as_index=False)[cols].sum())
    phase = add_rates(s.groupby("policy", as_index=False)[cols].sum())

    pd.set_option("display.width", 160)
    show = ["tracks", "greetings", "responses", "response_rate", "engagements_per_h", "hours"]
    print("\nPer policy\n", phase[["policy"] + show].round(3).to_string(index=False))
    print("\nPer day (H2: response rate across the week)\n",
          daily[["policy", "date"] + show].round(3).to_string(index=False))
    out = root.parent
    sessions.to_csv(out / "summary_sessions.csv", index=False)
    daily.to_csv(out / "summary_daily.csv", index=False)
    phase.to_csv(out / "summary_policy.csv", index=False)
    print(f"\nWrote summary_sessions.csv, summary_daily.csv, summary_policy.csv to {out}/")


if __name__ == "__main__":
    main()
