# coding=utf-8

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os

from absl import app
from absl import flags
from absl import logging

from gfootball.env import config
from gfootball.env import football_env

FLAGS = flags.FLAGS

flags.DEFINE_string('players', 'keyboard:left_players=1', 'Keyboard control')
flags.DEFINE_string('level', '', 'Level to play')
flags.DEFINE_enum('action_set', 'default', ['default', 'full'], 'Action set')
flags.DEFINE_bool('real_time', True, 'Real time gameplay')
flags.DEFINE_bool('render', True, 'Render game')

OUTPUT_FILE = 'frames_partida2.jsonl'


def extrair_frame(obs, frame):
    o = obs[0] if isinstance(obs, list) else obs

    ball = o.get("ball", [0, 0, 0])
    ball_dir = o.get("ball_direction", [0, 0, 0])
    score = o.get("score", [0, 0])

    ctrl = o.get("left_agent_controlled_player", [])
    ctrl = ctrl[0] if ctrl else None

    sticky = o.get("left_agent_sticky_actions", [])
    sticky = sticky[0].tolist() if sticky else None

    left_team = o.get("left_team", [])
    right_team = o.get("right_team", [])
    left_team_dir = o.get("left_team_direction", [])
    right_team_dir = o.get("right_team_direction", [])

    return {
        "frame": frame,
        "score_left": score[0],
        "score_right": score[1],
        "ball_x": float(ball[0]),
        "ball_y": float(ball[1]),
        "ball_z": float(ball[2]),
        "ball_dir_x": float(ball_dir[0]),
        "ball_dir_y": float(ball_dir[1]),
        "ball_dir_z": float(ball_dir[2]),
        "ball_owned_team": o.get("ball_owned_team", -1),
        "ball_owned_player": o.get("ball_owned_player", -1),
        "game_mode": o.get("game_mode", -1),
        "steps_left": o.get("steps_left", -1),
        "left_agent_controlled_player": ctrl,
        "left_agent_sticky_actions": sticky,
        "left_team": left_team.tolist() if hasattr(left_team, "tolist") else left_team,
        "right_team": right_team.tolist() if hasattr(right_team, "tolist") else right_team,
        "left_team_direction": left_team_dir.tolist() if hasattr(left_team_dir, "tolist") else left_team_dir,
        "right_team_direction": right_team_dir.tolist() if hasattr(right_team_dir, "tolist") else right_team_dir
    }


def main(_):
    print("ble")
    players = FLAGS.players.split(';') if FLAGS.players else ''

    cfg_values = {
        'action_set': FLAGS.action_set,
        'dump_full_episodes': True,
        'players': players,
        'real_time': FLAGS.real_time,
    }

    if FLAGS.level:
        cfg_values['level'] = FLAGS.level

    cfg = config.Config(cfg_values)
    env = football_env.FootballEnv(cfg)

    if FLAGS.render:
        env.render()

    print("Salvando em:", os.path.abspath(OUTPUT_FILE))

    f = open(OUTPUT_FILE, "w", encoding="utf-8")

    obs = env.reset()
    frame = 0

    try:
        while True:
            registro = extrair_frame(obs, frame)
            f.write(json.dumps(registro) + "\n")

            frame += 1

            obs, _, done, _ = env.step([])

            if done:
                print("Partida terminou. Frames salvos:", frame)
                obs = env.reset()
                frame = 0

    except KeyboardInterrupt:
        print("Encerrando...")
        env.write_dump('shutdown')
        f.close()
        exit(0)


if __name__ == '__main__':
    app.run(main)
