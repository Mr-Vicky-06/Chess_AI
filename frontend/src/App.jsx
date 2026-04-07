import React, { useState, useEffect, useCallback, useRef } from "react";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import "./index.css";

const API_URL = "http://localhost:8000";

function App() {
  const [game, setGame] = useState(new Chess());
  const [position, setPosition] = useState("start");
  const [moveHistory, setMoveHistory] = useState([]);
  const [evaluation, setEvaluation] = useState(0);
  const [isAiThinking, setIsAiThinking] = useState(false);
  const [status, setStatus] = useState("idle");
  const [isBackendOnline, setIsBackendOnline] = useState(false);

  // Check backend health
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_URL}/health`);
        const data = await res.json();
        setIsBackendOnline(data.status === "healthy");
      } catch (err) {
        setIsBackendOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 5000);
    return () => clearInterval(interval);
  }, []);

  const makeMove = useCallback(
    (move) => {
      try {
        const result = game.move(move);
        if (result === null) return false;

        const newGame = new Chess(game.fen());
        setGame(newGame);
        setPosition(newGame.fen());
        setMoveHistory((prev) => [...prev, result.san]);
        return true;
      } catch (err) {
        return false;
      }
    },
    [game]
  );

  const getAiMove = useCallback(async (fen) => {
    setIsAiThinking(true);
    setStatus("AI is calculating...");
    try {
      const res = await fetch(`${API_URL}/move`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fen }),
      });

      if (!res.ok) throw new Error("Backend error");

      const data = await res.json();
      
      // Artificial delay for better UX (so it doesn't feel instantaneous)
      setTimeout(() => {
        const moveObj = {
          from: data.move.slice(0, 2),
          to: data.move.slice(2, 4),
          promotion: "q",
        };

        const result = game.move(moveObj);
        if (result) {
          const newGame = new Chess(game.fen());
          setGame(newGame);
          setPosition(newGame.fen());
          setMoveHistory((prev) => [...prev, result.san]);
          setEvaluation(data.evaluation);
        }

        setIsAiThinking(false);
        setStatus("Your turn");
      }, 300);
    } catch (err) {
      console.error(err);
      setIsAiThinking(false);
      setStatus("Error: Backend offline");
    }
  }, [game]);

  useEffect(() => {
    if (game.turn() === "b" && !game.isGameOver() && !isAiThinking) {
      getAiMove(game.fen());
    }
    
    if (game.isGameOver()) {
      setStatus("Game Over: " + (game.isCheckmate() ? "Checkmate!" : "Draw"));
    }
  }, [game, getAiMove, isAiThinking]);

  function onDrop(sourceSquare, targetSquare) {
    if (game.turn() !== "w") return false;
    
    const move = makeMove({
      from: sourceSquare,
      to: targetSquare,
      promotion: "q",
    });

    return move;
  }

  const resetGame = async () => {
    try {
      const res = await fetch(`${API_URL}/reset`);
      const data = await res.json();
      const newGame = new Chess(data.fen);
      setGame(newGame);
      setPosition(data.fen);
      setMoveHistory([]);
      setEvaluation(0);
      setStatus("Game reset");
    } catch (err) {
      const newGame = new Chess();
      setGame(newGame);
      setPosition("start");
      setMoveHistory([]);
      setEvaluation(0);
      setStatus("Reset (local only)");
    }
  };

  const undoMove = () => {
    game.undo(); // Undo AI move
    game.undo(); // Undo User move
    setGame(new Chess(game.fen()));
    setPosition(game.fen());
    setMoveHistory((prev) => prev.slice(0, -2));
  };

  // Map eval -1..1 to 0..100%
  const evalPercent = ((evaluation + 1) / 2) * 100;

  return (
    <div className="app-container">
      <div className="header">
        <div className={`status-badge ${isBackendOnline ? 'status-online' : 'status-offline'}`}>
          {isBackendOnline ? 'SYSTEM ONLINE' : 'SYSTEM OFFLINE'}
        </div>
        <h1>ORION CHESS</h1>
        <p style={{ color: '#94a3b8', marginTop: '1rem', fontWeight: 500 }}>
          {status}
        </p>
      </div>

      <div className="dashboard">
        <div className="board-container">
          <Chessboard 
            position={position} 
            onPieceDrop={onDrop} 
            boardOrientation="white"
            customDarkSquareStyle={{ backgroundColor: "#1e293b" }}
            customLightSquareStyle={{ backgroundColor: "#334155" }}
            animationDuration={200}
          />
        </div>

        <div className="stats-panel">
          <div className="stat-card">
            <div className="stat-label">AI EVALUATION</div>
            <div className="stat-value">
              {evaluation > 0 ? `+${evaluation}` : evaluation}
            </div>
            <div className="eval-bar">
              <div 
                className="eval-progress" 
                style={{ width: `${evalPercent}%` }}
              ></div>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-label">MOVE HISTORY</div>
            <div className="history">
              {moveHistory.length === 0 && "No moves yet"}
              {moveHistory.map((move, i) => (
                <span key={i} style={{ display: 'inline-block', width: '25%', marginBottom: '0.5rem' }}>
                  {i % 2 === 0 ? `${Math.floor(i/2) + 1}. ` : ""}{move}
                </span>
              ))}
            </div>
          </div>

          <div className="controls">
            <button onClick={resetGame}>NEW GAME</button>
            <button className="secondary" onClick={undoMove}>UNDO</button>
          </div>
        </div>
      </div>
      
      <footer style={{ marginTop: '2rem', color: '#475569', fontSize: '0.75rem' }}>
        POWERED BY PYTORCH & MCTS REINFORCEMENT LEARNING
      </footer>
    </div>
  );
}

export default App;
