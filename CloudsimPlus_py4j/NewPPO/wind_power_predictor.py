"""
Wind Power Prediction Service using CViTRNN Model
用于数据中心的风电功率预测服务
"""

import os
import numpy as np
import torch
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

# Import CViTRNN model
import sys
sys.path.append(os.path.dirname(__file__))
from swf_models.cvitrnn_model import CViTRNNWithFullOutput


class WindPowerPredictor:
    """风电功率预测器"""

    def __init__(self,
                 model_path: str = 'swf_models/best_cvitrnn_model.pth',
                 scalers_path: str = 'swf_models/cvitrnn_scalers.pkl',
                 data_path: str = 'swf_models/cvitrnn_preprocessed_data.npz',
                 device: str = 'auto'):
        """
        Args:
            model_path: CViTRNN模型路径
            scalers_path: 归一化器路径
            data_path: 预处理数据路径
            device: 计算设备 ('auto', 'cpu', 'cuda')
        """
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Wind Power Predictor using device: {self.device}")

        # Load model
        self.model = self._load_model(model_path)

        # Load scalers
        self.scalers = self._load_scalers(scalers_path)

        # Load data info
        self.data_info = self._load_data_info(data_path)

        # Configuration
        self.lookback = 10  # Historical window
        self.horizon = 6    # Prediction horizon

        # Cache for recent predictions
        self.prediction_cache = {}

        print(f"✅ Wind Power Predictor initialized")
        print(f"   - {len(self.data_info['turbine_positions'])} turbines")
        print(f"   - {len(self.data_info['feature_columns'])} features")
        print(f"   - Lookback: {self.lookback} steps")
        print(f"   - Horizon: {self.horizon} steps")

    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load CViTRNN model"""
        print(f"Loading model from {model_path}...")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # Extract configuration
        if 'args' in checkpoint:
            args = checkpoint['args']
            embedding_dim = args.get('embedding_dim', 128)
            num_cells = args.get('num_cells', 2)
            num_heads = args.get('num_heads', 8)
            num_encoder_layers = args.get('num_encoder_layers', 3)
        else:
            # Default configuration
            embedding_dim = 128
            num_cells = 2
            num_heads = 8
            num_encoder_layers = 3

        # Determine spatial dimensions
        state_dict = checkpoint['model_state_dict']
        if 'hybrid_embedding.spatial_embeddings' in state_dict:
            input_channels = state_dict['hybrid_embedding.spatial_embeddings'].shape[0]
        else:
            input_channels = 16

        # Fixed spatial grid for wind farm
        H, W = 28, 6  # Based on your data

        # Create model
        model = CViTRNNWithFullOutput(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_cells=num_cells,
            num_heads=num_heads,
            num_encoder_layers=num_encoder_layers,
            spatial_dims=(H, W),
            dropout=0
        )

        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()

        print(f"✅ Model loaded successfully")
        return model

    def _load_scalers(self, scalers_path: str) -> Dict:
        """Load normalization scalers"""
        if not os.path.exists(scalers_path):
            raise FileNotFoundError(f"Scalers file not found: {scalers_path}")

        with open(scalers_path, 'rb') as f:
            scalers = pickle.load(f)

        print(f"✅ Loaded {len(scalers)} scalers")
        return scalers

    def _load_data_info(self, data_path: str) -> Dict:
        """Load data information"""
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        data = np.load(data_path, allow_pickle=True)

        info = {
            'feature_columns': list(data['feature_columns']),
            'turbine_positions': data['turbine_positions'].item(),
            'grid_shape': tuple(data['grid_shape']),
            'sample_data': data['train_frames'][:100]  # Keep sample for testing
        }

        return info

    def predict_from_history(self,
                            historical_data: np.ndarray,
                            turbine_id: Optional[int] = None) -> Dict:
        """
        Predict wind power from historical data

        Args:
            historical_data: (lookback, H, W, C) normalized historical frames
            turbine_id: Optional specific turbine ID to get predictions for

        Returns:
            Dictionary with predictions
        """
        if historical_data.shape[0] != self.lookback:
            raise ValueError(f"Expected {self.lookback} historical steps, got {historical_data.shape[0]}")

        # Convert to tensor
        input_tensor = torch.FloatTensor(historical_data).unsqueeze(0).to(self.device)

        # Model prediction
        with torch.no_grad():
            warm_up_outputs, predictions = self.model(input_tensor, target_len=self.horizon)

        # Convert to numpy
        predictions = predictions.squeeze(0).cpu().numpy()  # (horizon, H, W)

        # Extract power predictions for all turbines
        result = {
            'timestamp': datetime.now().isoformat(),
            'horizon': self.horizon,
            'predictions_normalized': predictions,
            'turbine_predictions': {}
        }

        # Get predictions for each turbine
        for tid, (h, w) in self.data_info['turbine_positions'].items():
            # Get normalized predictions for this turbine
            turbine_preds_norm = predictions[:, h, w]

            # Denormalize using the turbine's scaler
            scaler_key = f'turbine_{tid}_Patv'
            if scaler_key in self.scalers:
                scaler = self.scalers[scaler_key]
                # Reshape for scaler
                norm_values = turbine_preds_norm.reshape(-1, 1)
                # Inverse transform
                real_values = scaler.inverse_transform(norm_values).flatten()
                # Ensure non-negative
                real_values = np.maximum(0, real_values)
            else:
                # Simple denormalization if scaler not found
                real_values = turbine_preds_norm * 1500  # Assume max 1500 kW

            result['turbine_predictions'][tid] = {
                'normalized': turbine_preds_norm.tolist(),
                'power_kw': real_values.tolist()
            }

        # Calculate total farm power
        total_power = []
        for t in range(self.horizon):
            step_power = sum(
                result['turbine_predictions'][tid]['power_kw'][t]
                for tid in result['turbine_predictions']
            )
            total_power.append(step_power)

        result['total_farm_power_kw'] = total_power
        result['total_farm_power_mw'] = [p / 1000 for p in total_power]

        # If specific turbine requested
        if turbine_id and turbine_id in result['turbine_predictions']:
            result['requested_turbine'] = {
                'id': turbine_id,
                'predictions_kw': result['turbine_predictions'][turbine_id]['power_kw']
            }

        return result

    def predict_next_hours(self, hours: float = 1.5) -> Dict:
        """
        Predict wind power for next N hours using sample data

        Args:
            hours: Number of hours to predict (default 1.5 hours = 6 steps of 15 min)

        Returns:
            Prediction results
        """
        # Calculate steps (15 min per step)
        steps = int(hours * 4)
        steps = min(steps, self.horizon)

        # Use sample data for demonstration
        sample_input = self.data_info['sample_data'][-self.lookback:]

        # Get predictions
        result = self.predict_from_history(sample_input)

        # Add time information
        current_time = datetime.now()
        result['prediction_times'] = []
        for i in range(steps):
            future_time = current_time + timedelta(minutes=15 * (i + 1))
            result['prediction_times'].append(future_time.isoformat())

        # Trim to requested steps
        result['total_farm_power_kw'] = result['total_farm_power_kw'][:steps]
        result['total_farm_power_mw'] = result['total_farm_power_mw'][:steps]

        return result

    def get_turbine_status(self) -> Dict:
        """Get current status of all turbines"""
        return {
            'num_turbines': len(self.data_info['turbine_positions']),
            'turbine_ids': list(self.data_info['turbine_positions'].keys()),
            'grid_shape': self.data_info['grid_shape'],
            'features': self.data_info['feature_columns']
        }

    def predict_for_datacenter(self,
                              datacenter_power_demand_mw: float,
                              hours_ahead: float = 1.5) -> Dict:
        """
        Predict if wind farm can supply datacenter demand

        Args:
            datacenter_power_demand_mw: Datacenter power demand in MW
            hours_ahead: Hours to predict ahead

        Returns:
            Supply feasibility analysis
        """
        # Get wind power predictions
        predictions = self.predict_next_hours(hours_ahead)

        # Analyze supply capability
        supply_analysis = {
            'datacenter_demand_mw': datacenter_power_demand_mw,
            'prediction_horizon_hours': hours_ahead,
            'timesteps': []
        }

        for i, (time, power_mw) in enumerate(zip(
            predictions['prediction_times'],
            predictions['total_farm_power_mw']
        )):
            supply_ratio = power_mw / datacenter_power_demand_mw
            can_supply = supply_ratio >= 1.0

            supply_analysis['timesteps'].append({
                'time': time,
                'wind_power_mw': power_mw,
                'supply_ratio': supply_ratio,
                'can_fully_supply': can_supply,
                'deficit_mw': max(0, datacenter_power_demand_mw - power_mw),
                'surplus_mw': max(0, power_mw - datacenter_power_demand_mw)
            })

        # Summary statistics
        supply_ratios = [ts['supply_ratio'] for ts in supply_analysis['timesteps']]
        supply_analysis['summary'] = {
            'avg_supply_ratio': np.mean(supply_ratios),
            'min_supply_ratio': np.min(supply_ratios),
            'max_supply_ratio': np.max(supply_ratios),
            'can_fully_supply_percentage': np.mean([ts['can_fully_supply']
                                                    for ts in supply_analysis['timesteps']]) * 100,
            'total_deficit_mwh': sum(ts['deficit_mw'] for ts in supply_analysis['timesteps']) * 0.25,
            'total_surplus_mwh': sum(ts['surplus_mw'] for ts in supply_analysis['timesteps']) * 0.25
        }

        return supply_analysis


# Create global predictor instance (singleton)
_predictor_instance = None

def get_predictor(device='auto') -> WindPowerPredictor:
    """Get or create predictor instance"""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = WindPowerPredictor(device=device)
    return _predictor_instance