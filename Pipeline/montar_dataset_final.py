import json
import os

FRAMES_FILE = "frames_partida_com_relogio2.jsonl"
PASSES_FILE = "passes2.json"
CHUTES_FILE = "chutes2.json"
OUTPUT_FILE = "estados_replay.jsonl"

MOVE_TARGET_OFFSET = 3


def carregar_jsonl(path):
    dados = []
    if not os.path.exists(path):
        return dados

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                dados.append(json.loads(line))
    return dados


def carregar_json(path):
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def obter_proximo_id_partida(dataset_existente):
    """
    Se já existir dataset_final, pega o maior id_partida e soma +1.
    Se não existir nada, começa em 1.
    """
    if not dataset_existente:
        return 1

    ids = []
    for item in dataset_existente:
        if "id_partida" in item and isinstance(item["id_partida"], int):
            ids.append(item["id_partida"])

    if not ids:
        return 1

    return max(ids) + 1


def construir_mapa_eventos(eventos):
    """
    Retorna um dicionário:
    {
        frame: ["pass", "shot"]
    }
    """
    mapa = {}

    for evento in eventos:
        frame_inicio = evento["frame_inicio"]
        frame_fim = evento["frame_fim"]
        tipo = evento["tipo"]

        for frame in range(frame_inicio, frame_fim + 1):
            if frame not in mapa:
                mapa[frame] = []
            mapa[frame].append(tipo)

    return mapa


def construir_mapa_targets(eventos):
    """
    Retorna um dicionário com target apenas no frame_inicio:
    {
        frame_inicio: {
            "tipo": "pass" ou "shot",
            "target_x": ...,
            "target_y": ...
        }
    }
    """
    mapa = {}

    for evento in eventos:
        mapa[evento["frame_inicio"]] = {
            "tipo": evento["tipo"],
            "target_x": evento.get("target_x"),
            "target_y": evento.get("target_y"),
        }

    return mapa


def sticky_indica_sprint(sticky):
    if not sticky:
        return False
    return len(sticky) > 8 and sticky[8] == 1


def sticky_indica_movimento(sticky):
    if not sticky:
        return False
    # índices 0 a 7 = direções
    return any(v == 1 for v in sticky[:8])


def definir_action_label(frame):
    if frame["is_shot"] == 1:
        return "shot"
    if frame["is_pass"] == 1:
        return "pass"

    sticky = frame.get("left_agent_sticky_actions")

    if sticky_indica_sprint(sticky):
        return "sprint"
    if sticky_indica_movimento(sticky):
        return "move"
    return "idle"


def obter_posicao_futura_jogador(frames, frame_idx, offset=3):
    futuro_idx = min(frame_idx + offset, len(frames) - 1)

    frame_atual = frames[frame_idx]
    frame_futuro = frames[futuro_idx]

    ctrl_idx = frame_atual.get("left_agent_controlled_player", None)
    left_team_futuro = frame_futuro.get("left_team", [])

    if isinstance(ctrl_idx, int) and 0 <= ctrl_idx < len(left_team_futuro):
        pos = left_team_futuro[ctrl_idx]
        if isinstance(pos, list) and len(pos) >= 2:
            return pos[0], pos[1]

    return None, None


def processar_nova_partida(frames, passes, chutes, id_partida):
    """
    Processa apenas os arquivos atuais (frames/passes/chutes),
    gera os registros da nova partida com id_partida definido,
    e retorna a lista pronta para ser adicionada ao dataset final.
    """
    eventos = passes + chutes
    mapa_eventos = construir_mapa_eventos(eventos)
    mapa_targets = construir_mapa_targets(eventos)

    novos_registros = []

    for idx, frame in enumerate(frames):
        frame = dict(frame)  # cópia para evitar alterar o original na memória
        frame_id = frame["frame"]

        frame["id_partida"] = id_partida

        tipos = mapa_eventos.get(frame_id, [])

        frame["is_pass"] = 1 if "pass" in tipos else 0
        frame["is_shot"] = 1 if "shot" in tipos else 0
        frame["action_label"] = definir_action_label(frame)

        # default
        frame["target_x"] = None
        frame["target_y"] = None
        frame["coord_valid"] = 0

        # target de pass/shot: só no frame_inicio do evento
        if frame_id in mapa_targets:
            frame["target_x"] = mapa_targets[frame_id]["target_x"]
            frame["target_y"] = mapa_targets[frame_id]["target_y"]
            if frame["target_x"] is not None and frame["target_y"] is not None:
                frame["coord_valid"] = 1

        # target de move/sprint: posição futura do jogador controlado
        elif frame["action_label"] in ["move", "sprint"]:
            tx, ty = obter_posicao_futura_jogador(frames, idx, offset=MOVE_TARGET_OFFSET)
            frame["target_x"] = tx
            frame["target_y"] = ty
            if tx is not None and ty is not None:
                frame["coord_valid"] = 1

        # idle permanece sem coordenada válida

        novos_registros.append(frame)

    return novos_registros


def salvar_jsonl(path, dados):
    with open(path, "w", encoding="utf-8") as f:
        for item in dados:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    # 1. Carrega dataset antigo, se existir
    dataset_existente = carregar_jsonl(OUTPUT_FILE)

    # 2. Descobre o próximo id_partida automaticamente
    novo_id_partida = obter_proximo_id_partida(dataset_existente)

    # 3. Carrega arquivos atuais da nova partida
    frames = carregar_jsonl(FRAMES_FILE)
    passes = carregar_json(PASSES_FILE)
    chutes = carregar_json(CHUTES_FILE)

    if not frames:
        print("Nenhum frame encontrado para processar.")
        return

    # 4. Processa a nova partida
    novos_registros = processar_nova_partida(frames, passes, chutes, novo_id_partida)

    # 5. Junta base antiga + nova partida
    dataset_completo = dataset_existente + novos_registros

    # 6. Salva tudo de volta
    salvar_jsonl(OUTPUT_FILE, dataset_completo)

    print(f"Arquivo salvo: {OUTPUT_FILE}")
    print(f"Frames antigos mantidos: {len(dataset_existente)}")
    print(f"Frames adicionados da nova partida: {len(novos_registros)}")
    print(f"Novo id_partida atribuído: {novo_id_partida}")
    print(f"Total final de frames: {len(dataset_completo)}")


if __name__ == "__main__":
    main()
