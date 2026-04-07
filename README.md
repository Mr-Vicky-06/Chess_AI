# Production Chess AI

A complete, production-ready full-stack Chess AI project built with an elegant, modern React frontend and a powerful PyTorch/FastAPI backend. It leverages Deep Learning, specifically a Residual Neural Network trained to evaluate board states and policy probabilities. It utilizes Monte Carlo Tree Search (MCTS) for gameplay selection.

## 🌟 Features

- **PyTorch Neural Engine**: A full robust Residual Network predicting move probabilities (policy) and game outcome (value).
- **MCTS Driven Gameplay**: Explores move spaces using self-generated search trees similar to AlphaZero.
- **FastAPI Backend**: Seamless asynchronous interactions between the frontend chessboard and PyTorch models.
- **React UI**: Interactive chessboard, move highlightings, modern interface, powered by React and CSS.
- **Training Pipelines**: Supports both supervised learning from expert PGN data and pure Reinforcement Self-Play!

## 🚀 Installation & Setup

1. **Clone the Repo**
   ```bash
   git clone https://github.com/yourusername/chess_AI.git
   cd chess_AI
   ```

2. **Backend Setup**
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Frontend Setup**
   ```bash
   cd frontend
   npm install
   ```

## 🎮 Running the Application

Start Backend (FastAPI):
```bash
cd backend
uvicorn main:app --reload
```

Start Frontend (React):
```bash
cd frontend
npm run dev
```

## 🧠 Training

You can initiate the MCTS self-play engine to allow it to learn by itself:
```bash
cd backend
python train.py reinforcement
```

Alternatively, train via a PGN dataset:
```bash
cd backend
python train.py supervised --pgn path/to/dataset.pgn
```
