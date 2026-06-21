import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter
import math

FILE = "dataset_final.jsonl"

BATCH_SIZE = 64
EPOCHS = 60
LR = 0.001
ALPHA = 1.0
TOLERANCIA_FRAMES = 2


class FootballDataset(Dataset):
    def __init__(self, path):
        self.data = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

        self.label_encoder = LabelEncoder()
        self.actions = [d["action_label"] for d in self.data]
        self.label_encoder.fit(self.actions)

    def __len__(self):
        return len(self.data)

    def get_player_pos(self, team, idx):
        if isinstance(idx, int) and 0 <= idx < len(team):
            return team[idx]
        return [0.0, 0.0]

    def distance(self, a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def __getitem__(self, idx):
        d = self.data[idx]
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
        ctrl_pos = self.get_player_pos(left_team, ctrl)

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

        features.append(self.distance(ctrl_pos, [ball_x, ball_y]))
        features.append(self.distance([ball_x, ball_y], goal_right))
        features.append(self.distance(ctrl_pos, goal_right))

        if len(right_team) > 0:
            nearest_opp = min([self.distance(ctrl_pos, p) for p in right_team])
        else:
            nearest_opp = 0.0
        features.append(nearest_opp)

        teammates = [p for i, p in enumerate(left_team) if i != ctrl]

        if len(teammates) > 0:
            nearest_mate = min([self.distance(ctrl_pos, p) for p in teammates])
        else:
            nearest_mate = 0.0
        features.append(nearest_mate)

        score_diff = d.get("score_left", 0) - d.get("score_right", 0)
        features.append(score_diff)

        x = torch.tensor(features, dtype=torch.float32)

        y_class = self.label_encoder.transform([d["action_label"]])[0]
        y_class = torch.tensor(y_class, dtype=torch.long)

        tx = d["target_x"] if d["target_x"] is not None else 0.0
        ty = d["target_y"] if d["target_y"] is not None else 0.0
        y_reg = torch.tensor([tx, ty], dtype=torch.float32)

        coord_valid = torch.tensor(d["coord_valid"], dtype=torch.float32)

        return x, y_class, y_reg, coord_valid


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
        return self.class_head(h), self.reg_head(h)


def criar_pesos_classes(dataset):
    nomes_classes = list(dataset.label_encoder.classes_)

    pesos_dict = {
        "idle": 1.5,
        "move": 1.0,
        "pass": 1.0,
        "shot": 3.0,
        "sprint": 0.9
    }

    pesos = [pesos_dict[nome] for nome in nomes_classes]
    pesos = torch.tensor(pesos, dtype=torch.float32)

    print("Pesos por classe:")
    for nome, peso in zip(nomes_classes, pesos):
        print(f"{nome}: {peso.item()}")

    return pesos


def train():
    dataset = FootballDataset(FILE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    input_dim = len(dataset[0][0])
    num_classes = len(dataset.label_encoder.classes_)

    print("Input dim:", input_dim)
    print("Classes:", list(dataset.label_encoder.classes_))
    print("Distribuição:", Counter(dataset.actions))

    model = MLP(input_dim, num_classes)

    pesos_classes = criar_pesos_classes(dataset)

    criterion_class = nn.CrossEntropyLoss(weight=pesos_classes)
    criterion_reg = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for x, y_class, y_reg, coord_valid in dataloader:
            pred_class, pred_reg = model(x)

            loss_class = criterion_class(pred_class, y_class)

            mask = coord_valid.unsqueeze(1)

            if mask.sum() > 0:
                loss_reg = criterion_reg(pred_reg * mask, y_reg * mask)
            else:
                loss_reg = torch.tensor(0.0)

            loss = loss_class + ALPHA * loss_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1} | Loss: {total_loss:.4f}")

    return model, dataset


def avaliar_sem_tolerancia(model, dataset):
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for i in range(len(dataset)):
            x, y_class, _, _ = dataset[i]

            pred_class, _ = model(x.unsqueeze(0))
            pred = pred_class.argmax(dim=1).item()

            y_true.append(y_class.item())
            y_pred.append(pred)

    nomes_classes = dataset.label_encoder.classes_

    print("\n===== AVALIAÇÃO SEM TOLERÂNCIA =====")
    print(classification_report(
        y_true,
        y_pred,
        target_names=nomes_classes,
        zero_division=0
    ))

    print("Matriz de confusão:")
    print(confusion_matrix(y_true, y_pred))


def avaliar_com_tolerancia(model, dataset, tolerancia=2):
    model.eval()

    nomes_classes = dataset.label_encoder.classes_
    num_classes = len(nomes_classes)

    acertos_por_classe = Counter()
    total_por_classe = Counter()

    acertos_total = 0
    total = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            x, y_class, _, _ = dataset[i]

            pred_class, _ = model(x.unsqueeze(0))
            pred = pred_class.argmax(dim=1).item()

            classe_real = y_class.item()
            total_por_classe[classe_real] += 1

            ok = False

            for j in range(i, min(i + tolerancia + 1, len(dataset))):
                _, y_future, _, _ = dataset[j]

                if pred == y_future.item():
                    ok = True
                    break

            if ok:
                acertos_total += 1
                acertos_por_classe[classe_real] += 1

            total += 1

    print(f"\n===== AVALIAÇÃO COM TOLERÂNCIA DE {tolerancia} FRAMES =====")
    print(f"Acurácia geral com tolerância: {acertos_total / total:.4f}")

    print("\nAcurácia por classe com tolerância:")

    for classe_id in range(num_classes):
        nome = nomes_classes[classe_id]
        total_classe = total_por_classe[classe_id]
        acertos = acertos_por_classe[classe_id]

        acc = acertos / total_classe if total_classe > 0 else 0.0

        print(f"{nome}: {acc:.4f} ({acertos}/{total_classe})")

def salvar_modelo(model, dataset, path="modelo_mlp_grf_descarte.pth"):
    input_dim = len(dataset[0][0])
    num_classes = len(dataset.label_encoder.classes_)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_classes,
        "classes": list(dataset.label_encoder.classes_),
        "alpha": ALPHA,
        "pesos_classes": {
            "idle": 1.5,
            "move": 1.0,
            "pass": 1.0,
            "shot": 3.0,
            "sprint": 0.9
        }
    }

    torch.save(checkpoint, path)
    print(f"\nModelo salvo em: {path}")

def avaliar_coordenadas(model, dataset, tolerancia_dist=0.10):
    model.eval()

    erros = []
    acertos = 0
    total = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            x, _, y_reg, coord_valid = dataset[i]

            if coord_valid.item() == 0:
                continue

            _, pred_reg = model(x.unsqueeze(0))

            pred = pred_reg.squeeze(0)

            erro = torch.sqrt(torch.sum((pred - y_reg) ** 2)).item()

            erros.append(erro)

            if erro <= tolerancia_dist:
                acertos += 1

            total += 1

    if total == 0:
        print("\nNenhuma coordenada válida encontrada.")
        return

    erro_medio = sum(erros) / len(erros)
    acc_coord = acertos / total

    # print("\n===== AVALIAÇÃO DAS COORDENADAS =====")
    # print(f"Total com coordenada válida: {total}")
    # print(f"Erro médio de distância: {erro_medio:.4f}")
    # print(f"Acurácia com tolerância {tolerancia_dist}: {acc_coord:.4f}")
    # print(f"Acertos: {acertos}/{total}") 
if __name__ == "__main__":
    model, dataset = train()

    avaliar_sem_tolerancia(model, dataset)
    avaliar_com_tolerancia(model, dataset, tolerancia=TOLERANCIA_FRAMES)
    avaliar_coordenadas(model, dataset, tolerancia_dist=0.10)

    salvar_modelo(model, dataset)
