import io
import json
import math
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import chess
import chess.pgn

ROOT_DIR = Path(__file__).resolve().parent.parent
ENGINE_PATH = ROOT_DIR / "target" / "release" / "ailen.exe"
WEIGHTS_DIR = ROOT_DIR / "weights"
ARENA_HTML = Path(__file__).resolve().parent / "index.html"
ARENA_PGN_LOG = ROOT_DIR / "data" / "arena_games.pgn"


class UciEngineClient:
    def __init__(self, exe_path: Path):
        self.proc = subprocess.Popen(
            [str(exe_path)],
            cwd=str(ROOT_DIR),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        self._send("uci")
        self._read_until("uciok")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, marker: str) -> list[str]:
        assert self.proc.stdout is not None
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            lines.append(line)
            if line.startswith(marker):
                break
        return lines

    def configure(self, weights: str, batch_size: int, opening_temp: int, multipv: int = 1):
        with self.lock:
            if weights == "__heuristic__":
                self._send("setoption name WeightsFile value <empty>")
            else:
                self._send(f"setoption name WeightsFile value {weights}")
            self._send(f"setoption name BatchSize value {batch_size}")
            self._send(f"setoption name OpeningTemp value {opening_temp}")
            self._send(f"setoption name MultiPV value {max(1, multipv)}")
            self._send("isready")
            self._read_until("readyok")

    def search(self, fen: str, uci_moves: list[str], nodes: int | None = None, movetime_ms: int | None = None) -> dict:
        with self.lock:
            if uci_moves:
                self._send(f"position startpos moves {' '.join(uci_moves)}")
            else:
                self._send(f"position fen {fen}")
            if movetime_ms is not None:
                self._send(f"go movetime {int(movetime_ms)}")
            else:
                self._send(f"go nodes {int(nodes or 128)}")

            lines = self._read_until("bestmove")
            bestmove = None
            cp = 0
            mate_in = None
            wdl = [333, 334, 333]
            nps = 0
            pv = []
            multipv_lines: dict[int, dict] = {}
            for line in lines:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "info" and "score" in parts:
                    mpv = 1
                    if "multipv" in parts:
                        idx = parts.index("multipv")
                        if idx + 1 < len(parts):
                            mpv = int(parts[idx + 1])

                    line_cp = 0
                    line_mate = None
                    if "cp" in parts:
                        idx = parts.index("cp")
                        if idx + 1 < len(parts):
                            line_cp = int(parts[idx + 1])
                    elif "mate" in parts:
                        idx = parts.index("mate")
                        if idx + 1 < len(parts):
                            line_mate = int(parts[idx + 1])
                            line_cp = (30000 - abs(line_mate) * 100) * (1 if line_mate > 0 else -1)

                    line_wdl = [333, 334, 333]
                    if "wdl" in parts:
                        idx = parts.index("wdl")
                        if idx + 3 < len(parts):
                            line_wdl = [int(parts[idx + 1]), int(parts[idx + 2]), int(parts[idx + 3])]

                    line_nps = nps
                    if "nps" in parts:
                        idx = parts.index("nps")
                        if idx + 1 < len(parts):
                            line_nps = int(parts[idx + 1])

                    line_pv = []
                    if "pv" in parts:
                        idx = parts.index("pv")
                        line_pv = parts[idx + 1 :]

                    multipv_lines[mpv] = {
                        "multipv": mpv,
                        "cp": line_cp,
                        "mate": line_mate,
                        "wdl": line_wdl,
                        "pv": line_pv,
                    }
                    if mpv == 1:
                        cp = line_cp
                        mate_in = line_mate
                        wdl = line_wdl
                        nps = line_nps
                        pv = line_pv
                elif parts[0] == "bestmove" and len(parts) >= 2:
                    bestmove = parts[1]

            ordered_lines = [multipv_lines[k] for k in sorted(multipv_lines)]
            return {
                "bestmove": bestmove,
                "cp": cp,
                "mate": mate_in,
                "wdl": wdl,
                "nps": nps,
                "pv": pv,
                "lines": ordered_lines,
            }

    def close(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class ArenaState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.human_move_event = threading.Event()
        self.thread: threading.Thread | None = None

        self.white_model = "weights/ailen-tiny-v1.onnx"
        self.black_model = "__heuristic__"
        self.nodes = 128
        self.batch_size = 32
        self.delay_ms = 350
        self.opening_temp = 85

        self.board = chess.Board()
        self.uci_moves: list[str] = []
        self.san_moves: list[str] = []
        self.eval_history: list[int] = [0]  # White perspective cp
        self.last_info = {
            "cp_white": 0,
            "wdl_white": [333, 334, 333],
            "nps": 0,
            "pv": [],
            "last_move": None,
        }
        self.status_text = "Готово к запуску"
        self.result = "*"

    def snapshot(self) -> dict:
        with self.lock:
            is_white_human = self.white_model == "__human__"
            is_black_human = self.black_model == "__human__"
            human_turn = self.running and (
                (self.board.turn == chess.WHITE and is_white_human)
                or (self.board.turn == chess.BLACK and is_black_human)
            )
            return {
                "running": self.running,
                "fen": self.board.fen(),
                "turn": "w" if self.board.turn == chess.WHITE else "b",
                "human_turn": human_turn,
                "legal_moves": [m.uci() for m in self.board.legal_moves] if human_turn else [],
                "white_model": self.white_model,
                "black_model": self.black_model,
                "nodes": self.nodes,
                "batch_size": self.batch_size,
                "delay_ms": self.delay_ms,
                "san_moves": list(self.san_moves),
                "eval_history": list(self.eval_history),
                "last_info": dict(self.last_info),
                "status_text": self.status_text,
                "result": self.result,
                "in_check": self.board.is_check(),
            }

    def reset(self):
        self.stop()
        with self.lock:
            self.board = chess.Board()
            self.uci_moves = []
            self.san_moves = []
            self.eval_history = [0]
            self.last_info = {
                "cp_white": 0,
                "wdl_white": [333, 334, 333],
                "nps": 0,
                "pv": [],
                "last_move": None,
            }
            self.status_text = "Партия сброшена"
            self.result = "*"

    def stop(self):
        self.stop_event.set()
        self.human_move_event.set()
        t = self.thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3)
        with self.lock:
            self.running = False
            if self.result == "*":
                self.status_text = "Пауза"

    def start(self, white_model: str, black_model: str, nodes: int, batch_size: int, delay_ms: int, opening_temp: int = 85):
        self.stop()
        with self.lock:
            if self.board.is_game_over(claim_draw=True):
                self.board = chess.Board()
                self.uci_moves = []
                self.san_moves = []
                self.eval_history = [0]
                self.result = "*"

            self.white_model = white_model
            self.black_model = black_model
            self.nodes = max(1, min(4096, nodes))
            self.batch_size = max(1, min(256, batch_size))
            self.delay_ms = max(0, min(3000, delay_ms))
            self.opening_temp = max(0, min(200, opening_temp))
            self.stop_event.clear()
            self.human_move_event.clear()
            self.running = True
            self.status_text = "Запуск движков..."

        self.thread = threading.Thread(target=self._match_loop, daemon=True)
        self.thread.start()

    def submit_human_move(self, uci_str: str) -> tuple[bool, str]:
        with self.lock:
            if not self.running:
                return False, "Партия не запущена"
            turn = self.board.turn
            is_human = (turn == chess.WHITE and self.white_model == "__human__") or (
                turn == chess.BLACK and self.black_model == "__human__"
            )
            if not is_human:
                return False, "Сейчас ход движка"
            try:
                mv = chess.Move.from_uci(uci_str)
            except ValueError:
                return False, "Некорректный формат хода"
            if mv not in self.board.legal_moves:
                return False, "Нелегальный ход"

            san = self.board.san(mv)
            self.board.push(mv)
            self.uci_moves.append(uci_str)
            self.san_moves.append(san)
            self.last_info["last_move"] = uci_str

            if self.board.is_game_over(claim_draw=True):
                outcome = self.board.outcome(claim_draw=True)
                self.result = outcome.result() if outcome else "1/2-1/2"
                reason = outcome.termination.name if outcome else "DRAW"
                self.status_text = f"Финал ({reason}): {self.result}"
                self._append_pgn_locked()
                self.running = False

            self.human_move_event.set()
            return True, "OK"

    def _append_pgn_locked(self):
        try:
            ARENA_PGN_LOG.parent.mkdir(parents=True, exist_ok=True)
            game = chess.pgn.Game()
            game.headers["Event"] = "Ailen Arena"
            game.headers["White"] = Path(self.white_model).name if self.white_model != "__heuristic__" else "Heuristic"
            game.headers["Black"] = Path(self.black_model).name if self.black_model != "__heuristic__" else "Heuristic"
            game.headers["Result"] = self.result
            node = game
            b = chess.Board()
            for uci in self.uci_moves:
                mv = chess.Move.from_uci(uci)
                node = node.add_variation(mv)
                b.push(mv)
            with open(ARENA_PGN_LOG, "a", encoding="utf-8") as f:
                print(game, file=f, end="\n\n")
        except Exception:
            pass

    def _match_loop(self):
        if not ENGINE_PATH.exists():
            with self.lock:
                self.running = False
                self.status_text = f"Не найден {ENGINE_PATH}"
            return

        white_eng = None if self.white_model == "__human__" else UciEngineClient(ENGINE_PATH)
        black_eng = None if self.black_model == "__human__" else UciEngineClient(ENGINE_PATH)
        try:
            if white_eng:
                white_eng.configure(self.white_model, self.batch_size, self.opening_temp)
            if black_eng:
                black_eng.configure(self.black_model, self.batch_size, self.opening_temp)

            while not self.stop_event.is_set():
                with self.lock:
                    if self.board.is_game_over(claim_draw=True):
                        outcome = self.board.outcome(claim_draw=True)
                        self.result = outcome.result() if outcome else "1/2-1/2"
                        self.status_text = f"Игра окончена: {self.result}"
                        self.running = False
                        break
                    turn = self.board.turn
                    fen = self.board.fen()
                    moves_copy = list(self.uci_moves)
                    nodes = self.nodes
                    delay_ms = self.delay_ms
                    eng = white_eng if turn == chess.WHITE else black_eng
                    if eng is None:
                        self.status_text = (
                            "Ваш ход (белые)..." if turn == chess.WHITE else "Ваш ход (чёрные)..."
                        )
                    else:
                        self.status_text = "Ход белых..." if turn == chess.WHITE else "Ход чёрных..."

                if eng is None:
                    self.human_move_event.clear()
                    while not self.stop_event.is_set():
                        if self.human_move_event.wait(timeout=0.2):
                            break
                    continue

                res = eng.search(fen, moves_copy, nodes)
                bm = res["bestmove"]
                if not bm or bm == "0000":
                    with self.lock:
                        self.status_text = "Движок не вернул ход"
                        self.running = False
                    break

                with self.lock:
                    mv = chess.Move.from_uci(bm)
                    if mv not in self.board.legal_moves:
                        self.status_text = f"Нелегальный ход от движка: {bm}"
                        self.running = False
                        break
                    san = self.board.san(mv)
                    self.board.push(mv)
                    self.uci_moves.append(bm)
                    self.san_moves.append(san)

                    cp_white = res["cp"] if turn == chess.WHITE else -res["cp"]
                    wdl = res["wdl"]
                    wdl_white = wdl if turn == chess.WHITE else [wdl[2], wdl[1], wdl[0]]
                    self.eval_history.append(cp_white)
                    self.last_info = {
                        "cp_white": cp_white,
                        "wdl_white": wdl_white,
                        "nps": res["nps"],
                        "pv": res["pv"][:5],
                        "last_move": bm,
                    }

                    if self.board.is_game_over(claim_draw=True):
                        outcome = self.board.outcome(claim_draw=True)
                        self.result = outcome.result() if outcome else "1/2-1/2"
                        reason = outcome.termination.name if outcome else "DRAW"
                        self.status_text = f"Финал ({reason}): {self.result}"
                        self._append_pgn_locked()
                        self.running = False
                        break

                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)
        finally:
            if white_eng:
                white_eng.close()
            if black_eng:
                black_eng.close()


ARENA = ArenaState()
_BOT_STATUS_LOCK = threading.Lock()
_BOT_STATUS_CACHE: dict = {"ts": 0.0, "data": None}


def _http_get_json(url: str, accept: str = "application/json", timeout: float = 5.0):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "ailen-arena/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_player_games(platform: str, username: str, limit: int = 15) -> dict:
    user = username.strip()
    if not user:
        return {"error": "Укажи ник игрока", "games": []}

    platform = platform.lower().strip()
    try:
        if platform == "chesscom":
            arch_raw = _http_get_json(
                f"https://api.chess.com/pub/player/{quote(user.lower())}/games/archives",
                timeout=12.0,
            )
            archives = json.loads(arch_raw).get("archives") or []
            if not archives:
                return {"platform": "chesscom", "username": user, "games": [], "error": "У игрока нет архивов партий"}
            collected = []
            for arch_url in reversed(archives[-2:]):
                m_raw = _http_get_json(arch_url, timeout=12.0)
                m_games = json.loads(m_raw).get("games") or []
                for g in reversed(m_games):
                    if not g.get("pgn"):
                        continue
                    w = g.get("white") or {}
                    b = g.get("black") or {}
                    w_res = w.get("result", "")
                    b_res = b.get("result", "")
                    res_str = "1-0" if w_res == "win" else ("0-1" if b_res == "win" else "1/2-1/2")
                    collected.append({
                        "id": str(g.get("uuid") or g.get("url", "").split("/")[-1]),
                        "url": g.get("url", ""),
                        "white": w.get("username", "?"),
                        "black": b.get("username", "?"),
                        "white_rating": w.get("rating"),
                        "black_rating": b.get("rating"),
                        "result": res_str,
                        "speed": g.get("time_class", "?"),
                        "time_control": g.get("time_control", ""),
                        "rated": bool(g.get("rated", False)),
                        "end_time": g.get("end_time", 0),
                        "pgn": g.get("pgn", ""),
                    })
                    if len(collected) >= limit:
                        break
                if len(collected) >= limit:
                    break
            return {"platform": "chesscom", "username": user, "games": collected}

        elif platform == "lichess":
            raw = _http_get_json(
                f"https://lichess.org/api/games/user/{quote(user)}?max={limit}&pgnInJson=true&clocks=false&evals=false",
                accept="application/x-ndjson",
                timeout=12.0,
            )
            collected = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                g = json.loads(line)
                if not g.get("pgn"):
                    continue
                players = g.get("players") or {}
                w = players.get("white") or {}
                b = players.get("black") or {}
                winner = g.get("winner")
                res_str = "1-0" if winner == "white" else ("0-1" if winner == "black" else "1/2-1/2")
                clk = g.get("clock") or {}
                tc = f"{clk.get('initial', 0) // 60}+{clk.get('increment', 0)}" if clk else ""
                collected.append({
                    "id": g.get("id", ""),
                    "url": f"https://lichess.org/{g.get('id', '')}",
                    "white": (w.get("user") or {}).get("name") or f"AI {w.get('aiLevel', '?')}",
                    "black": (b.get("user") or {}).get("name") or f"AI {b.get('aiLevel', '?')}",
                    "white_rating": w.get("rating"),
                    "black_rating": b.get("rating"),
                    "result": res_str,
                    "speed": g.get("speed", "?"),
                    "time_control": tc,
                    "rated": bool(g.get("rated", False)),
                    "end_time": int((g.get("lastMoveAt") or g.get("createdAt") or 0) // 1000),
                    "pgn": g.get("pgn", ""),
                })
            return {"platform": "lichess", "username": user, "games": collected}
        return {"error": f"Неизвестная платформа: {platform}", "games": []}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"error": f"Игрок «{user}» не найден на {platform}", "games": []}
        if exc.code == 429:
            return {"error": f"{platform} временно ограничил запросы (429), попробуй через пару минут", "games": []}
        return {"error": f"HTTP {exc.code} при загрузке с {platform}", "games": []}
    except Exception as exc:
        return {"error": f"Ошибка сети: {exc}", "games": []}


def _win_prob_white(cp_white: int) -> float:
    return 1.0 / (1.0 + math.exp(-0.00368208 * max(-1500, min(1500, cp_white))))


def _classify_move(win_loss: float, is_best: bool) -> str:
    if is_best or win_loss <= 0.015:
        return "best"
    if win_loss <= 0.045:
        return "good"
    if win_loss <= 0.095:
        return "inaccuracy"
    if win_loss <= 0.185:
        return "mistake"
    return "blunder"


def _pv_to_san(board: chess.Board, uci_pv: list[str], max_moves: int = 6) -> list[str]:
    tmp = board.copy(stack=False)
    out = []
    for u in uci_pv[:max_moves]:
        try:
            mv = chess.Move.from_uci(u)
            if mv not in tmp.legal_moves:
                break
            out.append(tmp.san(mv))
            tmp.push(mv)
        except Exception:
            break
    return out


class GameAnalyzer:
    """Background PGN analyzer using Ailen UCI engine with MultiPV and move classification."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.state: dict = {
            "running": False,
            "done": 0,
            "total": 0,
            "model": "",
            "white": "",
            "black": "",
            "result": "*",
            "accuracy_white": None,
            "accuracy_black": None,
            "summary": {"white": {}, "black": {}},
            "plies": [],
            "error": "",
        }

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def stop(self):
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2)
        with self.lock:
            self.running = False
            self.state["running"] = False

    def start(self, pgn_text: str, model: str, movetime_ms: int = 600, batch_size: int = 64):
        self.stop()
        game = chess.pgn.read_game(io.StringIO(pgn_text.strip()))
        if game is None:
            with self.lock:
                self.state["error"] = "Не удалось прочитать PGN"
                self.state["running"] = False
            return

        board = game.board()
        moves = list(game.mainline_moves())
        if not moves:
            with self.lock:
                self.state["error"] = "В PGN нет ходов"
                self.state["running"] = False
            return

        self.stop_event.clear()
        with self.lock:
            self.running = True
            self.state = {
                "running": True,
                "done": 0,
                "total": len(moves) + 1,
                "model": model,
                "white": game.headers.get("White", "White"),
                "black": game.headers.get("Black", "Black"),
                "result": game.headers.get("Result", "*"),
                "accuracy_white": None,
                "accuracy_black": None,
                "summary": {
                    "white": {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
                    "black": {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
                },
                "plies": [],
                "error": "",
            }

        self.worker = threading.Thread(
            target=self._run,
            args=(board.fen(), [m.uci() for m in moves], model, max(100, min(5000, movetime_ms)), batch_size),
            daemon=True,
        )
        self.worker.start()

    def _run(self, start_fen: str, uci_moves: list[str], model: str, movetime_ms: int, batch_size: int):
        eng = None
        try:
            eng = UciEngineClient(ENGINE_PATH)
            eng.configure(model, batch_size=batch_size, opening_temp=0, multipv=3)

            board = chess.Board(start_fen)
            history_uci: list[str] = []
            prev_eval = None
            w_losses: list[float] = []
            b_losses: list[float] = []

            for ply in range(len(uci_moves) + 1):
                if self.stop_event.is_set():
                    break

                is_start = (start_fen == chess.STARTING_FEN)
                res = eng.search(
                    fen=start_fen if not is_start else board.fen(),
                    uci_moves=history_uci if is_start else [],
                    movetime_ms=movetime_ms,
                )

                sign = 1 if board.turn == chess.WHITE else -1
                cp_white = res["cp"] * sign
                mate_white = (res["mate"] * sign) if res.get("mate") is not None else None
                raw_wdl = res["wdl"]
                wdl_white = raw_wdl if board.turn == chess.WHITE else [raw_wdl[2], raw_wdl[1], raw_wdl[0]]
                win_prob_w = _win_prob_white(cp_white)

                best_uci = res["bestmove"] or ""
                best_san = ""
                if best_uci:
                    try:
                        bm = chess.Move.from_uci(best_uci)
                        if bm in board.legal_moves:
                            best_san = board.san(bm)
                    except Exception:
                        pass

                top_lines = []
                for ln in res.get("lines", [])[:3]:
                    ln_cp = ln["cp"] * sign
                    ln_mate = (ln["mate"] * sign) if ln.get("mate") is not None else None
                    top_lines.append({
                        "cp_white": ln_cp,
                        "mate_white": ln_mate,
                        "pv_san": _pv_to_san(board, ln.get("pv", []), max_moves=5),
                    })

                entry = {
                    "ply": ply,
                    "fen": board.fen(),
                    "san": None,
                    "uci": None,
                    "last_from": None,
                    "last_to": None,
                    "mover": None,
                    "cp_white": cp_white,
                    "mate_white": mate_white,
                    "wdl_white": wdl_white,
                    "win_prob_white": round(win_prob_w, 4),
                    "best_uci": best_uci,
                    "best_san": best_san,
                    "pv_san": _pv_to_san(board, res.get("pv", []), max_moves=6),
                    "top_lines": top_lines,
                    "tag": None,
                    "win_loss": 0.0,
                    "best_before_san": None,
                    "best_before_uci": None,
                }

                if ply > 0 and prev_eval is not None:
                    played_uci = uci_moves[ply - 1]
                    entry["uci"] = played_uci
                    entry["san"] = prev_eval["played_san"]
                    entry["last_from"] = played_uci[:2]
                    entry["last_to"] = played_uci[2:4]
                    mover = prev_eval["mover"]
                    entry["mover"] = mover
                    entry["best_before_san"] = prev_eval["best_san"]
                    entry["best_before_uci"] = prev_eval["best_uci"]

                    if mover == "white":
                        w_loss = max(0.0, prev_eval["win_prob_white"] - win_prob_w)
                        w_losses.append(w_loss)
                    else:
                        w_loss = max(0.0, (1.0 - prev_eval["win_prob_white"]) - (1.0 - win_prob_w))
                        b_losses.append(w_loss)

                    tag = _classify_move(w_loss, played_uci == prev_eval["best_uci"])
                    entry["tag"] = tag
                    entry["win_loss"] = round(w_loss * 100.0, 1)

                with self.lock:
                    self.state["plies"].append(entry)
                    self.state["done"] = ply + 1
                    if entry["tag"] and entry["mover"]:
                        self.state["summary"][entry["mover"]][entry["tag"]] += 1
                    if w_losses:
                        avg_w = sum(w_losses) / len(w_losses)
                        self.state["accuracy_white"] = round(max(0.0, min(100.0, 103.1668 * math.exp(-4.35 * avg_w) - 3.1668)), 1)
                    if b_losses:
                        avg_b = sum(b_losses) / len(b_losses)
                        self.state["accuracy_black"] = round(max(0.0, min(100.0, 103.1668 * math.exp(-4.35 * avg_b) - 3.1668)), 1)

                if ply < len(uci_moves):
                    mv = chess.Move.from_uci(uci_moves[ply])
                    played_san = board.san(mv)
                    mover_str = "white" if board.turn == chess.WHITE else "black"
                    prev_eval = {
                        "win_prob_white": win_prob_w,
                        "best_uci": best_uci,
                        "best_san": best_san,
                        "played_san": played_san,
                        "mover": mover_str,
                    }
                    history_uci.append(uci_moves[ply])
                    board.push(mv)
        except Exception as exc:
            with self.lock:
                self.state["error"] = str(exc)
        finally:
            if eng is not None:
                eng.close()
            with self.lock:
                self.running = False
                self.state["running"] = False


ANALYZER = GameAnalyzer()


def fetch_ailen_bot_status(bot_name: str = "AilenBOT") -> dict:
    now = time.time()
    with _BOT_STATUS_LOCK:
        cached = _BOT_STATUS_CACHE["data"]
        if cached is not None:
            ttl = 90.0 if "429" in str(cached.get("error") or "") else 30.0
            if (now - _BOT_STATUS_CACHE["ts"]) < ttl:
                return cached

    out = {
        "bot": bot_name,
        "online": False,
        "playing": False,
        "playing_id": None,
        "game_url": None,
        "tv_url": f"https://lichess.org/@/{bot_name}/tv",
        "ratings": {},
        "game": None,
        "error": None,
    }
    try:
        st_raw = json.loads(_http_get_json(f"https://lichess.org/api/users/status?ids={bot_name}&withGameIds=true"))
        if st_raw:
            st = st_raw[0]
            out["online"] = bool(st.get("online", False))
            out["playing"] = bool(st.get("playing", False))
            out["playing_id"] = st.get("playingId")

        user_raw = json.loads(_http_get_json(f"https://lichess.org/api/user/{bot_name}"))
        perfs = user_raw.get("perfs", {})
        for k in ("bullet", "blitz", "rapid"):
            p = perfs.get(k, {})
            if p.get("games", 0) > 0:
                out["ratings"][k] = {"rating": p.get("rating"), "games": p.get("games")}

        game_obj = None
        if out["playing"] and not out["playing_id"]:
            try:
                nd_live = _http_get_json(
                    f"https://lichess.org/api/games/user/{bot_name}?max=1&ongoing=true&pgnInJson=false",
                    accept="application/x-ndjson",
                ).strip()
                if nd_live:
                    live_obj = json.loads(nd_live.splitlines()[0])
                    if live_obj.get("id"):
                        out["playing_id"] = live_obj["id"]
                        game_obj = live_obj
            except Exception:
                pass

        if game_obj is None:
            if out["playing_id"]:
                try:
                    game_obj = json.loads(_http_get_json(f"https://lichess.org/game/export/{out['playing_id']}?pgnInJson=false"))
                except Exception:
                    game_obj = {"id": out["playing_id"]}
            else:
                nd = _http_get_json(
                    f"https://lichess.org/api/games/user/{bot_name}?max=1&pgnInJson=false",
                    accept="application/x-ndjson",
                ).strip()
                if nd:
                    game_obj = json.loads(nd.splitlines()[0])

        if game_obj and game_obj.get("id"):
            gid = game_obj["id"]
            out["game_url"] = f"https://lichess.org/{gid}"
            players = game_obj.get("players", {})
            w = players.get("white", {})
            b = players.get("black", {})
            wn = w.get("user", {}).get("name", "?")
            bn = b.get("user", {}).get("name", "?")
            me_white = wn.lower() == bot_name.lower()
            opp = b if me_white else w
            opp_name = opp.get("user", {}).get("name", "?")
            opp_rating = opp.get("rating")
            winner = game_obj.get("winner")
            if winner:
                res = "WIN" if ((winner == "white") == me_white) else "LOSS"
            elif game_obj.get("status") in ("draw", "stalemate", "repetition", "insufficient", "fifty"):
                res = "DRAW"
            else:
                res = game_obj.get("status", "live")
            out["game"] = {
                "id": gid,
                "color": "white" if me_white else "black",
                "opponent": opp_name,
                "opponent_rating": opp_rating,
                "speed": game_obj.get("speed"),
                "rated": bool(game_obj.get("rated", False)),
                "status": game_obj.get("status"),
                "result": res,
            }
    except Exception as exc:
        out["error"] = str(exc)
        with _BOT_STATUS_LOCK:
            prev = _BOT_STATUS_CACHE["data"]
            if prev:
                out["ratings"] = prev.get("ratings") or out["ratings"]
                out["game"] = prev.get("game") or out["game"]
                out["game_url"] = prev.get("game_url") or out["game_url"]

    with _BOT_STATUS_LOCK:
        _BOT_STATUS_CACHE["ts"] = time.time()
        _BOT_STATUS_CACHE["data"] = out
    return out


def _classify_model(name: str) -> tuple[str, tuple[int, str]]:
    low = name.lower()
    if "huge" in low or "large" in low:
        return "Huge / Large", (0, low)
    if "medium" in low:
        # Put newest versions & fp16 first
        is_fp16 = 0 if "fp16" in low else 1
        return "Medium (10.5M)", (is_fp16, low)
    if "small" in low:
        is_fp16 = 0 if "fp16" in low else 1
        return "Small (3.2M)", (is_fp16, low)
    return "Tiny / Эксперименты", (0, low)


def list_models() -> list[dict]:
    models = [
        {"id": "__human__", "label": "Человек (играть мышкой)", "group": "Режимы / База"},
        {"id": "__heuristic__", "label": "Heuristic (базовая эвристика без ONNX)", "group": "Режимы / База"},
    ]
    if WEIGHTS_DIR.exists():
        group_order = {"Huge / Large": 1, "Medium (10.5M)": 2, "Small (3.2M)": 3, "Tiny / Эксперименты": 4}
        onnx_items = []
        for p in WEIGHTS_DIR.glob("*.onnx"):
            rel = f"weights/{p.name}"
            size_mb = p.stat().st_size / (1024 * 1024)
            grp, sort_key = _classify_model(p.name)
            # Newer versions higher inside Medium/Small by reversing version part if needed
            onnx_items.append((group_order.get(grp, 9), sort_key[0], -p.stat().st_mtime, {
                "id": rel,
                "label": f"{p.name} ({size_mb:.1f} MB)",
                "group": grp,
            }))
        onnx_items.sort(key=lambda x: (x[0], x[1], x[2]))
        models.extend(item[3] for item in onnx_items)
    return models


class ArenaHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, data: dict, code: int = 200):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = ARENA_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif parsed.path == "/api/models":
            self._send_json({"models": list_models()})
        elif parsed.path == "/api/state":
            self._send_json(ARENA.snapshot())
        elif parsed.path == "/api/bot_status":
            self._send_json(fetch_ailen_bot_status())
        elif parsed.path == "/api/player_games":
            qs = parse_qs(parsed.query)
            platform = (qs.get("platform") or ["chesscom"])[0]
            username = (qs.get("username") or [""])[0]
            limit = int((qs.get("limit") or ["15"])[0])
            self._send_json(fetch_player_games(platform, username, limit=max(1, min(30, limit))))
        elif parsed.path == "/api/analyze/state":
            self._send_json(ANALYZER.snapshot())
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        payload = json.loads(body.decode("utf-8") or "{}")

        if parsed.path == "/api/start":
            ARENA.start(
                white_model=payload.get("white_model", "weights/ailen-tiny-v1.onnx"),
                black_model=payload.get("black_model", "__heuristic__"),
                nodes=int(payload.get("nodes", 128)),
                batch_size=int(payload.get("batch_size", 32)),
                delay_ms=int(payload.get("delay_ms", 350)),
                opening_temp=int(payload.get("opening_temp", 85)),
            )
            self._send_json(ARENA.snapshot())
        elif parsed.path == "/api/stop":
            ARENA.stop()
            self._send_json(ARENA.snapshot())
        elif parsed.path == "/api/reset":
            ARENA.reset()
            self._send_json(ARENA.snapshot())
        elif parsed.path == "/api/move":
            ok, msg = ARENA.submit_human_move(payload.get("move", ""))
            if ok:
                self._send_json(ARENA.snapshot())
            else:
                self._send_json({"error": msg}, code=400)
        elif parsed.path == "/api/analyze/start":
            ANALYZER.start(
                pgn_text=payload.get("pgn", ""),
                model=payload.get("model", "weights/ailen-medium-v3.2-fp16.onnx"),
                movetime_ms=int(payload.get("movetime_ms", 600)),
                batch_size=int(payload.get("batch_size", 64)),
            )
            self._send_json(ANALYZER.snapshot())
        elif parsed.path == "/api/analyze/stop":
            ANALYZER.stop()
            self._send_json(ANALYZER.snapshot())
        else:
            self.send_error(404)


def main():
    port = int(os.environ.get("AILEN_ARENA_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), ArenaHandler)
    print(f"Ailen Arena running at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
