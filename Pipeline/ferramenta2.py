# filtrar_erros_relevantes.py

import csv
import json
import math
import os

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# CONFIGURAÇÕES
# =========================

JSONL_PATH = "estados_replay.jsonl"
MODELO_PATH = "modelo_mlp_grf.pth"
VIDEO_PATH = "partida.mp4"

OUT_DIR = "resultado_erros_relevantes"

JSON_FPS = 10.0
VIDEO_OFFSET = 7.0

MIN_CONF = 0.45
MAX_PROB_REAL = 0.35
MAX_GAP = 3
DISTANCIA_MIN_EVENTOS = 40
LIMITE_EVENTOS = 100

ANTES = 4.0
DEPOIS = 2.0

PRIORIZAR_ACOES = ["pass", "shot", "sprint"]


class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.class_head = nn.Linear(128, num_classes)
        self.reg_head = nn.Linear(128, 2)

    def forward(self, x):
        h = self.shared(x)
        return self.class_head(h)


def distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def get_player_pos(team, idx):
    if isinstance(idx, int) and 0 <= idx < len(team):
        return team[idx]
    return [0.0, 0.0]


def extrair_features(d):
    features = []

    ball = d.get("ball", [
        d.get("ball_x", 0.0),
        d.get("ball_y", 0.0),
        d.get("ball_z", 0.0)
    ])

    ball_dir = d.get("ball_direction", [
        d.get("ball_dir_x", 0.0),
        d.get("ball_dir_y", 0.0),
        d.get("ball_dir_z", 0.0)
    ])

    features += ball
    features += ball_dir

    ball_x, ball_y, _ = ball

    features.append(d.get("score_left", 0))
    features.append(d.get("score_right", 0))
    features.append(d.get("steps_left", 0))
    features.append(d.get("game_mode", 0))
    features.append(d.get("ball_owned_team", -1))
    features.append(d.get("ball_owned_player", -1))

    left_team = d.get("left_team", [])
    right_team = d.get("right_team", [])
    left_dir = d.get("left_team_direction", [])
    right_dir = d.get("right_team_direction", [])

    for i in range(11):
        features += left_team[i] if i < len(left_team) else [0.0, 0.0]

    for i in range(11):
        features += right_team[i] if i < len(right_team) else [0.0, 0.0]

    for i in range(11):
        features += left_dir[i] if i < len(left_dir) else [0.0, 0.0]

    for i in range(11):
        features += right_dir[i] if i < len(right_dir) else [0.0, 0.0]

    ctrl = d.get("left_agent_controlled_player", 0)
    if ctrl is None:
        ctrl = 0

    ctrl_pos = get_player_pos(left_team, ctrl)

    features.append(ctrl)
    features += ctrl_pos

    if isinstance(ctrl, int) and 0 <= ctrl < len(left_dir):
        features += left_dir[ctrl]
    else:
        features += [0.0, 0.0]

    sticky = d.get("left_agent_sticky_actions", [])

    for i in range(10):
        features.append(sticky[i] if i < len(sticky) else 0)

    goal_right = [1.0, 0.0]

    features.append(distance(ctrl_pos, [ball_x, ball_y]))
    features.append(distance([ball_x, ball_y], goal_right))
    features.append(distance(ctrl_pos, goal_right))

    nearest_opp = min([distance(ctrl_pos, p) for p in right_team]) if len(right_team) > 0 else 0.0
    features.append(nearest_opp)

    teammates = [p for i, p in enumerate(left_team) if i != ctrl]
    nearest_mate = min([distance(ctrl_pos, p) for p in teammates]) if len(teammates) > 0 else 0.0
    features.append(nearest_mate)

    score_diff = d.get("score_left", 0) - d.get("score_right", 0)
    features.append(score_diff)

    return torch.tensor(features, dtype=torch.float32)


def carregar_modelo(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    input_dim = checkpoint["input_dim"]
    num_classes = checkpoint["num_classes"]
    classes = checkpoint["classes"]

    model = MLP(input_dim, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, classes, input_dim


def carregar_jsonl(path):
    dados = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dados.append(json.loads(line))

    return dados


def prever(model, classes, registro):
    x = extrair_features(registro).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

    pred_id = int(torch.argmax(probs).item())
    pred = classes[pred_id]
    conf = float(probs[pred_id].item())

    probs_dict = {
        classe: float(prob)
        for classe, prob in zip(classes, probs.tolist())
    }

    return pred, conf, probs_dict


def gerar_predicoes(model, classes, input_dim, dados):
    linhas = []

    for idx, d in enumerate(dados):
        frame = int(d["frame"])
        real = d.get("action_label", "desconhecida")

        x = extrair_features(d)

        if len(x) != input_dim:
            raise ValueError(f"Frame {frame}: features={len(x)}, modelo espera={input_dim}")

        pred, conf, probs = prever(model, classes, d)

        prob_real = probs.get(real, 0.0)
        divergencia = 1.0 - prob_real if real != "desconhecida" else 0.0

        ball_owned_team = d.get("ball_owned_team", -1)

        linha = {
            "idx": idx,
            "frame": frame,
            "real": real,
            "pred": pred,
            "conf_pred": conf,
            "prob_real": prob_real,
            "divergencia": divergencia,
            "erro": pred != real and real != "desconhecida",
            "ball_owned_team": ball_owned_team,
            "ball_owned_player": d.get("ball_owned_player", -1),
            "score_left": d.get("score_left", 0),
            "score_right": d.get("score_right", 0),
        }

        for classe in classes:
            linha[f"prob_{classe}"] = probs[classe]

        linhas.append(linha)

    return linhas


def eh_erro_relevante(linha):
    if not linha["erro"]:
        return False

    # Exclui erros quando a bola está com o adversário/time direito.
    if linha["ball_owned_team"] == 1:
        return False

    if float(linha["conf_pred"]) < MIN_CONF:
        return False

    if float(linha["prob_real"]) > MAX_PROB_REAL:
        return False

    if PRIORIZAR_ACOES:
        if linha["real"] not in PRIORIZAR_ACOES and linha["pred"] not in PRIORIZAR_ACOES:
            return False

    return True


def agrupar_erros_relevantes(linhas):
    eventos = []
    evento_atual = []

    for linha in linhas:
        relevante = eh_erro_relevante(linha)

        if not relevante:
            if evento_atual:
                eventos.append(evento_atual)
                evento_atual = []
            continue

        if not evento_atual:
            evento_atual = [linha]
            continue

        frame_anterior = int(evento_atual[-1]["frame"])
        frame_atual = int(linha["frame"])

        if frame_atual - frame_anterior <= MAX_GAP:
            evento_atual.append(linha)
        else:
            eventos.append(evento_atual)
            evento_atual = [linha]

    if evento_atual:
        eventos.append(evento_atual)

    return eventos


def resumir_evento(evento, evento_id):
    melhor = max(
        evento,
        key=lambda x: (
            float(x["divergencia"]),
            float(x["conf_pred"])
        )
    )

    inicio = int(evento[0]["frame"])
    fim = int(evento[-1]["frame"])
    duracao = fim - inicio + 1

    resumo = melhor.copy()
    resumo["evento_id"] = evento_id
    resumo["inicio_evento"] = inicio
    resumo["fim_evento"] = fim
    resumo["duracao_evento_frames"] = duracao
    resumo["frame_corte"] = int(melhor["frame"])

    resumo["motivo"] = (
        "Erro relevante em lance com posse não adversária: modelo previu "
        "ação diferente da ação real com confiança razoável."
    )

    return resumo


def filtrar_eventos_distantes(eventos_resumidos):
    selecionados = []

    eventos_ordenados = sorted(
        eventos_resumidos,
        key=lambda x: (
            -float(x["divergencia"]),
            -float(x["conf_pred"]),
            -int(x["duracao_evento_frames"])
        )
    )

    for e in eventos_ordenados:
        if len(selecionados) >= LIMITE_EVENTOS:
            break

        frame = int(e["frame_corte"])

        muito_perto = False

        for s in selecionados:
            if abs(frame - int(s["frame_corte"])) < DISTANCIA_MIN_EVENTOS:
                muito_perto = True
                break

        if not muito_perto:
            selecionados.append(e)

    return sorted(selecionados, key=lambda x: int(x["frame_corte"]))


def salvar_csv(linhas, output_csv):
    if not linhas:
        print("Nenhum evento encontrado.")
        return

    campos = sorted(set().union(*(l.keys() for l in linhas)))

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)


def desenhar_overlay(frame_img, info):
    linhas = [
        f"Evento: {info['evento_id']}",
        f"Frame corte: {info['frame_corte']}",
        f"Evento: {info['inicio_evento']} - {info['fim_evento']}",
        f"Jogador fez: {info['real']}",
        f"Modelo previu: {info['pred']} ({float(info['conf_pred']) * 100:.1f}%)",
        f"Prob. acao real: {float(info['prob_real']) * 100:.1f}%",
        f"Divergencia: {float(info['divergencia']) * 100:.1f}%",
        "Momento para revisao"
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    thickness = 2
    x, y = 30, 40

    box_w = 860
    box_h = 300

    cv2.rectangle(frame_img, (20, 15), (20 + box_w, 15 + box_h), (0, 0, 0), -1)

    for i, texto in enumerate(linhas):
        cv2.putText(
            frame_img,
            texto,
            (x, y + i * 32),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    return frame_img


def gerar_clipe(video_path, output_path, info):
    frame_json = int(info["frame_corte"])

    inicio_s = max(0, VIDEO_OFFSET + (frame_json / JSON_FPS) - ANTES)
    fim_s = VIDEO_OFFSET + (frame_json / JSON_FPS) + DEPOIS

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Não consegui abrir o vídeo.")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    inicio_video_frame = int(inicio_s * video_fps)
    fim_video_frame = int(fim_s * video_fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio_video_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, video_fps, (largura, altura))

    atual = inicio_video_frame

    while atual <= fim_video_frame:
        ret, frame_img = cap.read()

        if not ret:
            break

        frame_img = desenhar_overlay(frame_img, info)
        writer.write(frame_img)

        atual += 1

    cap.release()
    writer.release()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    clipes_dir = os.path.join(OUT_DIR, "clipes")
    os.makedirs(clipes_dir, exist_ok=True)

    print("Carregando modelo...")
    model, classes, input_dim = carregar_modelo(MODELO_PATH)

    print("Carregando JSONL...")
    dados = carregar_jsonl(JSONL_PATH)

    print("Gerando predições...")
    linhas = gerar_predicoes(model, classes, input_dim, dados)

    total_frames = len(linhas)
    total_erros = sum(1 for l in linhas if l["erro"])
    erros_sem_adversario = sum(
        1 for l in linhas
        if l["erro"] and l["ball_owned_team"] != 1
    )

    print(f"Frames totais: {total_frames}")
    print(f"Erros frame a frame: {total_erros}")
    print(f"Erros sem posse do adversário: {erros_sem_adversario}")

    print("Agrupando erros relevantes...")
    eventos = agrupar_erros_relevantes(linhas)

    eventos_resumidos = [
        resumir_evento(evento, i + 1)
        for i, evento in enumerate(eventos)
    ]

    print(f"Eventos relevantes antes do filtro de distância: {len(eventos_resumidos)}")

    selecionados = filtrar_eventos_distantes(eventos_resumidos)

    print(f"Eventos selecionados para clipes: {len(selecionados)}")

    csv_path = os.path.join(OUT_DIR, "erros_relevantes.csv")
    salvar_csv(selecionados, csv_path)

    print("CSV salvo em:", csv_path)

    print("\nGerando clipes...")

    for i, info in enumerate(selecionados, start=1):
        output_clip = os.path.join(
            clipes_dir,
            f"erro_{i:03d}_frame_{info['frame_corte']}.mp4"
        )

        gerar_clipe(
            video_path=VIDEO_PATH,
            output_path=output_clip,
            info=info
        )

    print("\nFinalizado.")
    print("Saída:", OUT_DIR)
    print("CSV:", csv_path)
    print("Clipes:", clipes_dir)


if __name__ == "__main__":
    main()
