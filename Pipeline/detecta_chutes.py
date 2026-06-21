import json
import math

INPUT_FILE = "frames_partida2.jsonl"
OUTPUT_FILE = "chutes2.json"

MIN_BALL_SPEED = 0.030
MIN_DIR_X = 0.03
LOOKAHEAD_FRAMES = 12
GOAL_LOOKAHEAD_FRAMES = 12
TARGET_OFFSET_FRAMES = 3


def carregar_frames(path):
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def velocidade_bola(frame):
    dx = frame.get("ball_dir_x", 0.0) or 0.0
    dy = frame.get("ball_dir_y", 0.0) or 0.0
    dz = frame.get("ball_dir_z", 0.0) or 0.0
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def virou_gol(frames, frame_idx, score_left_inicial):
    fim = min(frame_idx + GOAL_LOOKAHEAD_FRAMES + 1, len(frames))
    for k in range(frame_idx, fim):
        if frames[k]["score_left"] > score_left_inicial:
            return True
    return False


def obter_target_chute(frames, frame_origem):
    idx = min(frame_origem + TARGET_OFFSET_FRAMES, len(frames) - 1)
    frame_target = frames[idx]
    return frame_target.get("ball_x"), frame_target.get("ball_y")


def detectar_chutes(frames):
    chutes = []
    n = len(frames)

    i = 0
    while i < n - 1:
        atual = frames[i]

        if atual["ball_owned_team"] == 0 and atual["ball_owned_player"] != -1:
            ball_x = atual.get("ball_x", 0)
            ball_y = abs(atual.get("ball_y", 0))

            if ball_x < 0.35 or ball_y > 0.22:
                i += 1
                continue

            score_left = atual["score_left"]
            jogador_origem = atual["ball_owned_player"]

            for j in range(i + 1, min(i + 1 + LOOKAHEAD_FRAMES, n)):
                prox = frames[j]

                # chute: bola sai do seu time e fica livre
                saiu_do_controle = prox["ball_owned_team"] == -1

                vel = velocidade_bola(prox)
                dir_x = prox.get("ball_dir_x", 0.0) or 0.0

                if saiu_do_controle and vel >= MIN_BALL_SPEED and dir_x >= MIN_DIR_X:
                    target_x, target_y = obter_target_chute(frames, atual["frame"])

                    chutes.append({
                        "frame_origem": atual["frame"],
                        "frame_deteccao": prox["frame"],
                        "clock_origem": atual.get("clock"),
                        "clock_deteccao": prox.get("clock"),
                        "jogador_origem": jogador_origem,
                        "ball_x_origem": atual.get("ball_x"),
                        "ball_y_origem": atual.get("ball_y"),
                        "velocidade_detectada": round(vel, 5),
                        "dir_x_detectada": round(dir_x, 5),
                        "virou_gol": virou_gol(frames, j, score_left),
                        "target_x": target_x,
                        "target_y": target_y,
                    })
                    i = j
                    break

                # companheiro recebeu rápido -> provavelmente não foi chute
                if prox["ball_owned_team"] == 0 and prox["ball_owned_player"] != jogador_origem:
                    break

        i += 1

    return chutes


def montar_eventos_padronizados(lista_eventos):
    eventos = []
    for e in lista_eventos:
        eventos.append({
            "frame_inicio": e["frame_origem"],
            "frame_fim": e["frame_deteccao"],
            "tipo": "shot",
            "target_x": e["target_x"],
            "target_y": e["target_y"],
        })
    return eventos


def salvar_eventos_json(eventos, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(eventos, f, indent=4, ensure_ascii=False)


def main():
    frames = carregar_frames(INPUT_FILE)
    chutes = detectar_chutes(frames)

    print(f"Quantidade de chutes detectados: {len(chutes)}")

    if chutes:
        primeiro = chutes[0]
        print("\nPrimeiro chute detectado:")
        print(f"Frame origem: {primeiro['frame_origem']}")
        print(f"Frame detecção: {primeiro['frame_deteccao']}")
        print(f"Relógio origem: {primeiro['clock_origem']}")
        print(f"Relógio detecção: {primeiro['clock_deteccao']}")
        print(f"Jogador origem: {primeiro['jogador_origem']}")
        print(f"Posição da bola na origem: ({primeiro['ball_x_origem']}, {primeiro['ball_y_origem']})")
        print(f"Velocidade detectada: {primeiro['velocidade_detectada']}")
        print(f"Direção X detectada: {primeiro['dir_x_detectada']}")
        print(f"Virou gol? {primeiro['virou_gol']}")
        print(f"Target X: {primeiro['target_x']}")
        print(f"Target Y: {primeiro['target_y']}")
    else:
        print("Nenhum chute detectado.")

    eventos = montar_eventos_padronizados(chutes)
    salvar_eventos_json(eventos, OUTPUT_FILE)
    print(f"\nArquivo salvo: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
