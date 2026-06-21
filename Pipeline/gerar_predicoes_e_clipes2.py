import argparse
import csv
import json
import math
import os

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    nearest_opp = (
        min([distance(ctrl_pos, p) for p in right_team])
        if len(right_team) > 0 else 0.0
    )

    features.append(nearest_opp)

    teammates = [p for i, p in enumerate(left_team) if i != ctrl]

    nearest_mate = (
        min([distance(ctrl_pos, p) for p in teammates])
        if len(teammates) > 0 else 0.0
    )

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


def prever_registro(model, classes, registro):
    x = extrair_features(registro).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

    pred_id = int(torch.argmax(probs).item())

    return {
        "pred": classes[pred_id],
        "conf": float(probs[pred_id].item()),
        "probs": {
            classe: float(prob)
            for classe, prob in zip(classes, probs.tolist())
        }
    }


def gerar_predicoes_csv(model, classes, input_dim, dados, output_csv):
    linhas = []

    for d in dados:
        frame = int(d["frame"])

        x = extrair_features(d)

        if len(x) != input_dim:
            raise ValueError(
                f"Frame {frame}: features={len(x)}, "
                f"modelo espera={input_dim}"
            )

        r = prever_registro(model, classes, d)

        real = d.get("action_label", "desconhecida")
        correto = "sim" if real == r["pred"] else "nao"

        linha = {
            "frame": frame,
            "real": real,
            "pred": r["pred"],
            "conf": r["conf"],
            "correto": correto
        }

        for classe in classes:
            linha[f"prob_{classe}"] = r["probs"][classe]

        linhas.append(linha)

    campos = list(linhas[0].keys())

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)

    return linhas


def selecionar_momentos(
    linhas,
    max_clips,
    min_frame=0,
    distancia_min_frames=80
):
    escolhidos = []

    linhas = [
        l for l in linhas
        if int(l["frame"]) >= min_frame
    ]

    def pode_adicionar(frame):
        for e in escolhidos:
            if abs(frame - int(e["frame"])) < distancia_min_frames:
                return False
        return True

    classes_desejadas = [
        "idle",
        "move",
        "pass",
        "shot",
        "sprint"
    ]

    for classe in classes_desejadas:

        candidatos = [
            l for l in linhas
            if l["real"] == classe
            and l["pred"] == classe
        ]

        candidatos = sorted(
            candidatos,
            key=lambda x: float(x["conf"]),
            reverse=True
        )

        for c in candidatos:
            frame = int(c["frame"])

            if pode_adicionar(frame):
                escolhidos.append(c)
                break

    # completa o restante com acertos confiantes
    restantes = sorted(
        [
            l for l in linhas
            if l["correto"] == "sim"
        ],
        key=lambda x: float(x["conf"]),
        reverse=True
    )

    for r in restantes:
        if len(escolhidos) >= max_clips:
            break

        frame = int(r["frame"])

        if pode_adicionar(frame):
            escolhidos.append(r)

    return sorted(
        escolhidos,
        key=lambda x: int(x["frame"])
    )
def desenhar_overlay(frame_img, info):
    real = info["real"]
    pred = info["pred"]
    conf = float(info["conf"]) * 100
    correto = info["correto"].upper()
    frame_id = info["frame"]

    x, y = 30, 40
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2

    linhas = [
        f"Frame: {frame_id}",
        f"Real: {real}",
        f"Previsto: {pred}",
        f"Confianca: {conf:.1f}%",
        f"Acertou: {correto}",
    ]

    box_w = 430
    box_h = 180

    cv2.rectangle(
        frame_img,
        (20, 15),
        (20 + box_w, 15 + box_h),
        (0, 0, 0),
        -1
    )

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


def gerar_clipe(
    video_path,
    output_path,
    info,
    json_fps,
    antes,
    depois,
    video_offset
):
    frame_json = int(info["frame"])

    inicio_s = max(
        0,
        video_offset + (frame_json / json_fps) - antes
    )

    fim_s = (
        video_offset + (frame_json / json_fps) + depois
    )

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

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        video_fps,
        (largura, altura)
    )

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
    parser = argparse.ArgumentParser()

    parser.add_argument("--jsonl", default="estados_replay.jsonl")
    parser.add_argument("--modelo", default="modelo_mlp_grf.pth")
    parser.add_argument("--video", required=True)

    parser.add_argument("--out_dir", default="resultado_replay")

    parser.add_argument("--json_fps", type=float, default=10.0)

    parser.add_argument("--max_clips", type=int, default=10)

    parser.add_argument("--antes", type=float, default=2.0)
    parser.add_argument("--depois", type=float, default=2.0)

    parser.add_argument("--min_frame", type=int, default=0)

    parser.add_argument(
        "--distancia_min_frames",
        type=int,
        default=80
    )

    parser.add_argument(
        "--video_offset",
        type=float,
        default=0.0
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pred_csv = os.path.join(
        args.out_dir,
        "predicoes.csv"
    )

    clips_dir = os.path.join(
        args.out_dir,
        "clipes"
    )

    os.makedirs(clips_dir, exist_ok=True)

    print("Carregando modelo...")
    model, classes, input_dim = carregar_modelo(args.modelo)

    print("Carregando JSONL...")
    dados = carregar_jsonl(args.jsonl)

    print("Gerando predicoes.csv...")

    linhas = gerar_predicoes_csv(
        model,
        classes,
        input_dim,
        dados,
        pred_csv
    )

    print("CSV salvo em:", pred_csv)

    print("Selecionando momentos importantes...")

    momentos = selecionar_momentos(
        linhas,
        args.max_clips,
        min_frame=args.min_frame,
        distancia_min_frames=args.distancia_min_frames
    )

    print("\nMomentos escolhidos:")

    for m in momentos:
        print(
            f"frame={m['frame']} | "
            f"real={m['real']} | "
            f"pred={m['pred']} | "
            f"conf={float(m['conf']) * 100:.1f}% | "
            f"correto={m['correto']}"
        )

    print("\nGerando clipes...")

    for i, info in enumerate(momentos, start=1):
        output_clip = os.path.join(
            clips_dir,
            f"clip_{i:02d}_frame_{info['frame']}.mp4"
        )

        gerar_clipe(
            video_path=args.video,
            output_path=output_clip,
            info=info,
            json_fps=args.json_fps,
            antes=args.antes,
            depois=args.depois,
            video_offset=args.video_offset
        )

    print("\nFinalizado.")
    print("Predições:", pred_csv)
    print("Clipes:", clips_dir)


if __name__ == "__main__":
    main()
