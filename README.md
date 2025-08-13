# PPO CliffWalking with TensorBoard

A complete implementation of Proximal Policy Optimization (PPO) on the CliffWalking environment using Stable Baselines 3, with comprehensive TensorBoard logging and evaluation tools.

## 🎯 Project Overview

This project trains a PPO agent to navigate the CliffWalking environment - a 4×12 grid where the agent must move from start to goal while avoiding falling off a cliff. The optimal solution finds the shortest safe path.

**Key Features:**
- ✅ PPO implementation with optimized hyperparameters
- ✅ One-hot observation encoding for better MLP performance
- ✅ Comprehensive TensorBoard logging
- ✅ Evaluation with success/cliff rate metrics
- ✅ Human-readable policy visualization
- ✅ Modular, configurable architecture

## 📁 Project Structure

```
cliffppo/
├── main.py                  # CLI entrypoint (train/eval modes)
├── config.py                # Centralized hyperparameters & settings
├── env.py                   # Environment builder + one-hot wrapper
├── train.py                 # Model creation & training loop
├── callbacks.py             # Evaluation callbacks & metrics
├── evaluate.py              # Standalone evaluation utilities
├── demo_human.py            # Visualize learned policy in action
├── check_libraries.py       # Verify required dependencies
├── manual_tensorboard.py    # Manual control with TensorBoard logging
├── requirements.txt         # Python dependencies
├── models/                  # Saved models (created during training)
└── runs/                    # TensorBoard logs (created during training)
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Installation
```bash
python check_libraries.py
```

### 3. Train a PPO Agent
```bash
python main.py --mode train
```

### 4. Monitor Training
```bash
tensorboard --logdir runs
```
Open http://localhost:6006 in your browser

### 5. Evaluate the Trained Model
```bash
python main.py --mode eval --model_path models/final.zip
```

### 6. Watch the Learned Policy
```bash
python demo_human.py
```

## 📋 File Descriptions

### Core Training Files

**`main.py`** - Main CLI interface
- **Train mode**: `python main.py --mode train`
- **Eval mode**: `python main.py --mode eval --model_path models/final.zip`
- Handles the complete training/evaluation pipeline

**`config.py`** - Centralized configuration
- All hyperparameters in one place
- Easy to modify training settings
- Reproducible experiments

**`env.py`** - Environment setup
- `make_cliff_env()`: Creates CliffWalking with wrappers
- `OneHotObservationWrapper`: Converts discrete states to 48-dim vectors
- Time limit wrapper to prevent infinite episodes

**`train.py`** - Training logic
- `create_model()`: Builds PPO with proper configuration
- `train()`: Runs the training loop
- TensorBoard integration

**`callbacks.py`** - Evaluation & monitoring
- `build_callbacks()`: Creates EvalCallback for periodic evaluation
- Automatic best model saving
- Custom metrics logging

**`evaluate.py`** - Evaluation utilities
- `evaluate_policy_once()`: Comprehensive model assessment
- Success rate, cliff rate, episode length metrics
- Standalone evaluation independent of training

### Visualization & Demo Files

**`demo_human.py`** - Policy visualization
- Watch trained agent navigate in real-time
- ASCII grid display with step-by-step movement
- Configurable speed and episode count
- Outcome statistics (success/cliff/timeout rates)

**`manual_tensorboard.py`** - Manual control with logging
- Human-controlled agent using arrow keys
- Real-time TensorBoard logging of cumulative rewards
- Educational tool for understanding the environment

**`check_libraries.py`** - Dependency verification
- Checks all required libraries are installed
- Shows version information
- Helps troubleshoot installation issues

## 🎮 How to Use

### Training a New Model

1. **Start Training:**
   ```bash
   python main.py --mode train
   ```

2. **Monitor Progress:**
   ```bash
   tensorboard --logdir runs
   ```
   - Open http://localhost:6006
   - Watch `rollout/ep_rew_mean` trend upward
   - Monitor `train/approx_kl` for stability

3. **Training Output:**
   ```
   Saved final model to: models/final.zip
   (If EvalCallback found a better checkpoint, it lives in: models/best/)
   
   === Post-training evaluation summary ===
   mean_reward:  -15.20  ± 2.45
   mean_len:     15.2 steps
   success_rate: 85.0%
   cliff_rate:   15.0%
   ```

### Evaluating a Trained Model

```bash
python main.py --mode eval --model_path models/final.zip
```

**Output:**
```
=== Evaluation summary ===
mean_reward:  -15.20  ± 2.45
mean_len:     15.2 steps
success_rate: 85.0%
cliff_rate:   15.0%
```

### Watching the Learned Policy

1. **Edit demo_human.py** (optional):
   ```python
   MODEL_PATH = "models/final.zip"  # or "models/best/best_model.zip"
   EPISODES = 10                    # number of episodes to watch
   SLEEP = 0.10                     # seconds between steps
   ```

2. **Run the demo:**
   ```bash
   python demo_human.py
   ```

3. **Watch the agent navigate:**
   ```
   === Episode 1 ===
   oooooooooooo
   oooooooooooo
   oooooooooooo
   SxxxxxxxxxxG
   
   Episode 1 finished: success | steps=13 | return=-13
   ```

## 📊 TensorBoard Metrics

### Performance Metrics
- **`rollout/ep_rew_mean`**: Average episode reward (should trend upward)
- **`rollout/ep_len_mean`**: Average episode length (should stabilize)
- **`eval/mean_reward`**: Evaluation performance (lower variance)

### Training Diagnostics
- **`train/entropy_loss`**: Exploration level (should decrease gradually)
- **`train/approx_kl`**: Policy update magnitude (should be small/steady)
- **`train/clip_fraction`**: PPO clipping rate (should be moderate)
- **`train/value_loss`**: Value function learning (should stabilize)
- **`train/explained_variance`**: Value prediction quality (should increase)

## ⚙️ Configuration

Edit `config.py` to customize training:

```python
@dataclass
class Config:
    # Training duration
    total_timesteps: int = 200_000
    
    # PPO hyperparameters
    learning_rate: float = 7e-4
    n_steps: int = 1024
    batch_size: int = 256
    
    # Environment settings
    time_limit: int = 200
    one_hot_obs: bool = True
    
    # Evaluation
    eval_freq: int = 10_000
    n_eval_episodes: int = 10
```

## 🎯 Expected Results

**Good Performance:**
- **Success Rate**: 80-95%
- **Average Reward**: -15 to -25 (near optimal path cost)
- **Episode Length**: ~13-20 steps (shortest safe path)

**Training Time:**
- ~5-10 minutes on CPU
- Faster with GPU (if available)

## 🔧 Troubleshooting

### Common Issues

1. **Training not improving:**
   - Increase `total_timesteps`
   - Try different `learning_rate`
   - Check `train/approx_kl` for stability

2. **High cliff rate:**
   - Increase `ent_coef` for more exploration
   - Extend `n_steps` for better policy updates

3. **TensorBoard not showing data:**
   - Ensure `tensorboard_log` path is correct
   - Check file permissions in `runs/` directory

4. **Model not found for evaluation:**
   - Verify model path exists
   - Train first: `python main.py --mode train`

### Performance Tips

- **GPU Acceleration**: Install PyTorch with CUDA for faster training
- **Hyperparameter Tuning**: Experiment with learning rate and batch size
- **Longer Training**: Increase `total_timesteps` for better performance

## 📚 References

- [Stable Baselines 3 Documentation](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [CliffWalking Environment](https://gymnasium.farama.org/environments/toy_text/cliff_walking/)

## 🤝 Contributing

Feel free to:
- Experiment with different hyperparameters
- Add new evaluation metrics
- Extend to other environments
- Improve the visualization tools

---

**Happy Training! 🚀**
