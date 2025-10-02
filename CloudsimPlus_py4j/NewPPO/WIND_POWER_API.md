# Wind Power Prediction API

## Overview
Integration of CViTRNN wind power prediction model with PPO reinforcement learning server for datacenter energy management.

## Setup

### 1. Required Files
Ensure these files exist in `swf_models/` directory:
- `best_cvitrnn_model.pth` - Trained CViTRNN model
- `cvitrnn_scalers.pkl` - Normalization scalers
- `cvitrnn_preprocessed_data.npz` - Preprocessed data with turbine info
- `cvitrnn_model.py` - Model definition

### 2. Start Server
```bash
python app_cli.py --port 5001 --dc-num 10 --hosts 25
```

## API Endpoints

### 1. Get Turbine Status
```bash
GET /wind_turbine_status
```

Response:
```json
{
  "num_turbines": 134,
  "turbine_ids": [1, 2, 3, ...],
  "grid_shape": [28, 6],
  "features": ["Wspd", "Wdir", "Etmp", ...]
}
```

### 2. Predict Wind Power

#### General Prediction
```bash
POST /predict_wind_power
```

Request:
```json
{
  "hours_ahead": 1.5  // Optional, default 1.5 hours
}
```

Response:
```json
{
  "timestamp": "2024-01-01T12:00:00",
  "horizon": 6,
  "total_farm_power_mw": [45.2, 46.8, 44.5, ...],
  "turbine_predictions": {
    "1": {"power_kw": [800, 810, 795, ...]},
    "2": {"power_kw": [750, 765, 740, ...]},
    ...
  }
}
```

#### Specific Turbine
```json
{
  "turbine_id": 5,
  "hours_ahead": 1.0
}
```

### 3. Datacenter Supply Analysis
```bash
POST /predict_for_datacenter
```

Request:
```json
{
  "datacenter_power_mw": 20.0,
  "hours_ahead": 1.5
}
```

Response:
```json
{
  "datacenter_demand_mw": 20.0,
  "summary": {
    "avg_supply_ratio": 2.25,
    "can_fully_supply_percentage": 100.0,
    "total_deficit_mwh": 0.0,
    "total_surplus_mwh": 15.5
  },
  "timesteps": [
    {
      "time": "2024-01-01T12:15:00",
      "wind_power_mw": 45.2,
      "supply_ratio": 2.26,
      "can_fully_supply": true,
      "deficit_mw": 0,
      "surplus_mw": 25.2
    },
    ...
  ]
}
```

## Testing

### Run Test Script
```bash
python test_wind_api.py

# Or specify custom server
python test_wind_api.py http://localhost:5001
```

### Interactive Testing
```bash
python test_wind_api.py
# Select mode 2 for interactive
```

## Integration with CloudSim Plus

The wind power predictions can be used by CloudSim Plus to:
1. Schedule workloads based on renewable energy availability
2. Optimize VM placement during high wind power periods
3. Implement carbon-aware scheduling policies
4. Balance between grid and renewable energy usage

### Example Usage in Java
```java
// Get wind power prediction from Python server
HttpClient client = HttpClient.newHttpClient();
HttpRequest request = HttpRequest.newBuilder()
    .uri(URI.create("http://localhost:5001/predict_for_datacenter"))
    .POST(HttpRequest.BodyPublishers.ofString(
        "{\"datacenter_power_mw\": 20.0, \"hours_ahead\": 1.5}"
    ))
    .build();

HttpResponse<String> response = client.send(request,
    HttpResponse.BodyHandlers.ofString());

// Parse JSON response and use for scheduling decisions
JSONObject result = new JSONObject(response.body());
double avgSupplyRatio = result.getJSONObject("summary")
    .getDouble("avg_supply_ratio");
```

## Model Details

- **Input**: 10 historical timesteps (2.5 hours)
- **Output**: 6 future timesteps (1.5 hours)
- **Time Resolution**: 15 minutes per step
- **Turbines**: 134 wind turbines
- **Features**: 16 meteorological and operational features
- **Architecture**: CViTRNN (Vision Transformer + RNN hybrid)

## Troubleshooting

1. **Model files not found**: Ensure all files are in `swf_models/` directory
2. **Out of memory**: Use `--no-gpu` flag to force CPU usage
3. **Prediction errors**: Check that input data shape matches (10, 28, 6, 16)