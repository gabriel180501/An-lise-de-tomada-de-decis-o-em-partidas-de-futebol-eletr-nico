import json
import os

INPUT_FILE = "frames_partida2.jsonl"
OUTPUT_FILE = "passes2.json"

# janela máxima entre origem e recepção
MAX_GAP_FRAMES = 40

# opcional: exigir que a bola fique "solta" ou sem posse em algum momento
EXIGIR_BOLA_SOLTA = False

# quantos passes imprimir no debug
DEBUG_MAX_PASSES = 10


def carregar_frames(path):
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def detectar_passes(frames):
    passes = []

    i = 0
    n = len(frames)
    debug_count = 0

    while i < n - 1:
        atual = frames[i]

        # origem: time esquerdo com posse
        if atual["ball_owned_team"] == 0 and atual["ball_owned_player"] != -1:
            jogador_origem = atual["ball_owned_player"]
            score_left = atual["score_left"]
            score_right = atual["score_right"]

            viu_bola_solta = False

            # procura nos próximos frames alguém do mesmo time recebendo
            for j in range(i + 1, min(i + 1 + MAX_GAP_FRAMES, n)):
                prox = frames[j]

                # se saiu gol no meio, cancela essa tentativa
                if prox["score_left"] != score_left or prox["score_right"] != score_right:
                    break

                if prox["ball_owned_team"] == -1:
                    viu_bola_solta = True

                # recepção por outro jogador do mesmo time
                if (
                    prox["ball_owned_team"] == 0
                    and prox["ball_owned_player"] != -1
                    and prox["ball_owned_player"] != jogador_origem
                ):
                    if EXIGIR_BOLA_SOLTA and not viu_bola_solta:
                        break

                    evento = {
                        "frame_origem": atual["frame"],
                        "frame_recepcao": prox["frame"],
                        "clock_origem": atual.get("clock"),
                        "clock_recepcao": prox.get("clock"),
                        "jogador_origem": jogador_origem,
                        "jogador_destino": prox["ball_owned_player"],
                        "target_x": prox.get("ball_x"),
                        "target_y": prox.get("ball_y"),
                    }

                    if debug_count < DEBUG_MAX_PASSES:
                        print(
                            f"DEBUG PASS {debug_count}: "
                            f"inicio={evento['frame_origem']} fim={evento['frame_recepcao']} "
                            f"ball_fim=({evento['target_x']}, {evento['target_y']})"
                        )
                        debug_count += 1

                    passes.append(evento)

                    i = j
                    break

                # adversário pegou antes -> não foi passe
                if prox["ball_owned_team"] == 1:
                    break

        i += 1

    return passes


def montar_eventos_padronizados(pass_list):
    eventos = []
    for p in pass_list:
        eventos.append({
            "frame_inicio": p["frame_origem"],
            "frame_fim": p["frame_recepcao"],
            "tipo": "pass",
            "target_x": p["target_x"],
            "target_y": p["target_y"],
        })
    return eventos


def salvar_eventos_json(eventos, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(eventos, f, indent=4, ensure_ascii=False)


def main():
    print("INPUT_FILE :", os.path.abspath(INPUT_FILE))
    print("OUTPUT_FILE:", os.path.abspath(OUTPUT_FILE))

    frames = carregar_frames(INPUT_FILE)
    passes = detectar_passes(frames)

    print(f"\nQuantidade de passes detectados: {len(passes)}")

    if passes:
        primeiro = passes[0]
        print("\nPrimeiro passe detectado:")
        print(f"Frame origem: {primeiro['frame_origem']}")
        print(f"Frame recepção: {primeiro['frame_recepcao']}")
        print(f"Relógio origem: {primeiro['clock_origem']}")
        print(f"Relógio recepção: {primeiro['clock_recepcao']}")
        print(f"Jogador origem: {primeiro['jogador_origem']}")
        print(f"Jogador destino: {primeiro['jogador_destino']}")
        print(f"Target X: {primeiro['target_x']}")
        print(f"Target Y: {primeiro['target_y']}")
    else:
        print("Nenhum passe detectado.")

    eventos = montar_eventos_padronizados(passes)
    salvar_eventos_json(eventos, OUTPUT_FILE)
    print(f"\nArquivo salvo: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
