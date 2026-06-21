import json
from pathlib import Path

INPUT_FILE = "frames_partida2.jsonl"
OUTPUT_FILE = "frames_partida_com_relogio2.jsonl"

MATCH_MINUTES = 90


def format_clock(total_seconds: float) -> str:
    total_seconds = max(0, min(int(round(total_seconds)), MATCH_MINUTES * 60))
    mm = total_seconds // 60
    ss = total_seconds % 60
    return f"{mm:02d}:{ss:02d}"


def clock_to_seconds(clock_str: str) -> int:
    mm, ss = clock_str.split(":")
    return int(mm) * 60 + int(ss)


def load_frames(path: str):
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def main():
    frames = load_frames(INPUT_FILE)
    if not frames:
        print("Arquivo vazio.")
        return

    # usa o maior valor encontrado como início da partida
    max_steps_left = max(frame.get("steps_left", 0) for frame in frames)
    total_match_seconds = MATCH_MINUTES * 60

    prev_score_left = None
    prev_score_right = None
    goal_events = []

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for frame in frames:
            steps_left = frame.get("steps_left", 0)

            elapsed_ratio = (max_steps_left - steps_left) / max_steps_left if max_steps_left else 0
            elapsed_seconds = elapsed_ratio * total_match_seconds

            frame["clock_seconds"] = round(elapsed_seconds, 3)
            frame["clock"] = format_clock(elapsed_seconds)

            score_left = frame.get("score_left", 0)
            score_right = frame.get("score_right", 0)

            frame["goal_left"] = False
            frame["goal_right"] = False

            if prev_score_left is not None and score_left > prev_score_left:
                frame["goal_left"] = True
                goal_events.append({
                    "team": "left",
                    "frame": frame["frame"],
                    "clock": frame["clock"],
                    "score_left": score_left,
                    "score_right": score_right
                })

            if prev_score_right is not None and score_right > prev_score_right:
                frame["goal_right"] = True
                goal_events.append({
                    "team": "right",
                    "frame": frame["frame"],
                    "clock": frame["clock"],
                    "score_left": score_left,
                    "score_right": score_right
                })

            prev_score_left = score_left
            prev_score_right = score_right

            out.write(json.dumps(frame, ensure_ascii=False) + "\n")

    print(f"Arquivo salvo em: {Path(OUTPUT_FILE).resolve()}")
    print(f"Frames processados: {len(frames)}")
    print(f"steps_left inicial detectado: {max_steps_left}")

    target_clock = "14:48"
    target_seconds = clock_to_seconds(target_clock)

    closest = min(
        frames,
        key=lambda fr: abs(
            (((max_steps_left - fr.get("steps_left", 0)) / max_steps_left) * total_match_seconds) - target_seconds
        )
    )

    closest_elapsed = ((max_steps_left - closest.get("steps_left", 0)) / max_steps_left) * total_match_seconds

    print("\nFrame mais próximo de 14:48:")
    print({
        "frame": closest["frame"],
        "clock": format_clock(closest_elapsed),
        "score_left": closest.get("score_left"),
        "score_right": closest.get("score_right"),
        "ball_x": closest.get("ball_x"),
        "ball_y": closest.get("ball_y"),
        "ball_z": closest.get("ball_z"),
        "ball_owned_team": closest.get("ball_owned_team"),
        "ball_owned_player": closest.get("ball_owned_player"),
    })

    print("\nGols detectados:")
    if goal_events:
        for g in goal_events:
            print(g)
    else:
        print("Nenhum gol detectado.")


if __name__ == "__main__":
    main()
