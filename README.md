<div align="center">

# ♟️ DeepChess Engine
**A Production-Ready AI Chess Engine built with PyTorch, FastAPI, and React**

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/react-%2320232a.svg?style=for-the-badge&logo=react&logoColor=%2361DAFB)](https://reactjs.org/)
[![Vite](https://img.shields.io/badge/vite-%23646CFF.svg?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg?style=for-the-badge)](https://GitHub.com/Mr-Vicky-06/Chess_AI/graphs/commit-activity)

*An end-to-end Machine Learning ecosystem showcasing Reinforcement Learning via Self-Play (AlphaZero/MCTS) and high-performance Web-Socket integrations.*

---

</div>

## 🌌 Overview

DeepChess is a comprehensive full-stack application designed to explore advanced machine learning paradigms in the domain of chess logic. By integrating a deep convolutional residual network (ResNet) to evaluate board positions with a Monte Carlo Tree Search (MCTS) algorithm, this project mimics the self-taught reinforcement learning mechanisms popularized by DeepMind's AlphaZero.

The ecosystem is split into three robust components:
1. **PyTorch AI Engine**: Calculates positional value and policy (probability distributions for next moves).
2. **FastAPI Backend**: Orchestrates neural network inferences and manages the actual chess logic efficiently via Python.
3. **React UI**: A sleek, performant interface leveraging modern client-side rendering for a buttery-smooth chessboard experience.

---

## ✨ System Architecture

```mermaid
graph TD;
    subgraph Frontend [React Application]
    A[Interactive Chessboard] -->|Move Dispatch| B(Move Validator & UI State)
    B -->|REST / WebSocket| C{API Gateway}
    end

    subgraph Backend [FastAPI Server]
    C -->|Position Representation| D(Python Chess Logic Engine)
    D -->|Board Tensor Matrix| E[PyTorch ResNet Model]
    E -->|Value & Policy Distribution| D
    D -->|MCTS Move Selection| C
    end

    subgraph Training [RL Pipeline]
    F[MCTS Self-Play Engine] -->|Simulated Games| G[(Replay Buffer)]
    G -->|Batched Tensors| E
    end
```

---

## 🚀 Key Features

*   **AlphaZero-style Intelligence**: Employs an iterative Monte Carlo Tree Search combined with policy/value network evaluations.
*   **Dual Training Capabilities**: Supports both supervised learning (on massive `.pgn` datasets holding human expert games) AND autonomous Reinforcement Learning (Self-Play).
*   **Lightning Fast Backend**: Built on FastAPI leveraging Pydantic and async Python standards.
*   **Beautiful UI**: Complete dynamic React chessboard with drag-and-drop mechanisms and valid move highlight suggestions.
*   **Modular Checkpoints**: Auto-saves `.pt` checkpoints continuously as the agent refines its understanding of the game.

---

## 🛠️ Installation & Setup

### 1. Acquire the Source
Clone the project securely to your workspace:
```bash
git clone https://github.com/Mr-Vicky-06/Chess_AI.git
cd Chess_AI
```

### 2. Backend Orchestration (AI Engine & API)
Spin up the Python environment that houses the FastAPI web service and PyTorch tensors:
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows users: venv\Scripts\activate
pip install -r requirements.txt

# Start the uvicorn development server
uvicorn main:app --reload
```

### 3. Frontend Initialization (React / Vite)
Start the client application to view and play against the AI:
```bash
cd frontend
npm install
npm run dev
```

---

## 🧠 Model Training (Autonomous Self-Play)

A core pillar of DeepChess is its ability to teach itself through Reinforcement Learning. You can trigger an autonomous self-play environment where the engine plays continuously against itself. Data traces are aggregated into a Replay Buffer which continuously calculates cross-entropy loss against the PyTorch policy distributions.

Execute the RL pipeline natively:
```bash
cd backend
python train.py reinforcement --iterations 50
```

*For Supervised Learning via Grandmaster datasets:*
```bash
# Ensure a .pgn file is mapped properly
python train.py supervised --pgn ../data/expert_games.pgn
```

---

<div align="center">
  <br>
  Built with passion by <b><a href="https://github.com/Mr-Vicky-06">Mr-Vicky-06</a></b>
  <br><br>
</div>
