"""
Test script for Wind Power Prediction API
测试风电功率预测API
"""

import requests
import json
import numpy as np
from datetime import datetime


def test_wind_api(base_url="http://localhost:5001"):
    """Test all wind power prediction endpoints"""

    print("=" * 80)
    print("Wind Power Prediction API Test")
    print("=" * 80)
    print(f"Base URL: {base_url}\n")

    # Test 1: Get turbine status
    print("1. Testing GET /wind_turbine_status...")
    print("-" * 40)
    try:
        response = requests.get(f"{base_url}/wind_turbine_status")
        if response.status_code == 200:
            status = response.json()
            print(f"✅ Success!")
            print(f"   - Number of turbines: {status['num_turbines']}")
            print(f"   - Grid shape: {status['grid_shape']}")
            print(f"   - Features: {len(status['features'])} features")
            print(f"   - Sample turbine IDs: {status['turbine_ids'][:5]}...")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"❌ Connection error: {e}")

    # Test 2: Predict wind power (general)
    print("\n2. Testing POST /predict_wind_power (next 1.5 hours)...")
    print("-" * 40)
    try:
        payload = {
            "hours_ahead": 1.5
        }
        response = requests.post(
            f"{base_url}/predict_wind_power",
            json=payload
        )
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Success!")
            print(f"   - Prediction horizon: {result.get('horizon', 6)} steps")
            print(f"   - Total farm power predictions (MW):")
            if 'total_farm_power_mw' in result:
                for i, power in enumerate(result['total_farm_power_mw'][:3]):
                    print(f"     Step {i+1}: {power:.2f} MW")
            print(f"   - Number of turbines predicted: {len(result.get('turbine_predictions', {}))}")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 3: Predict for specific turbine
    print("\n3. Testing POST /predict_wind_power (specific turbine)...")
    print("-" * 40)
    try:
        payload = {
            "turbine_id": 1,
            "hours_ahead": 0.5  # 30 minutes (2 steps)
        }
        response = requests.post(
            f"{base_url}/predict_wind_power",
            json=payload
        )
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Success!")
            print(f"   - Turbine ID: {result.get('turbine_id', 'N/A')}")
            if 'predictions_kw' in result:
                print(f"   - Power predictions (kW):")
                for i, power in enumerate(result['predictions_kw'][:2]):
                    print(f"     Step {i+1}: {power:.2f} kW")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 4: Predict for datacenter supply
    print("\n4. Testing POST /predict_for_datacenter...")
    print("-" * 40)

    # Test different datacenter sizes
    datacenter_scenarios = [
        {"name": "Small DC", "power_mw": 5.0},
        {"name": "Medium DC", "power_mw": 20.0},
        {"name": "Large DC", "power_mw": 50.0}
    ]

    for scenario in datacenter_scenarios:
        print(f"\n   Testing {scenario['name']} ({scenario['power_mw']} MW):")
        try:
            payload = {
                "datacenter_power_mw": scenario['power_mw'],
                "hours_ahead": 1.0  # 1 hour ahead
            }
            response = requests.post(
                f"{base_url}/predict_for_datacenter",
                json=payload
            )
            if response.status_code == 200:
                result = response.json()
                summary = result.get('summary', {})
                print(f"   ✅ Success!")
                print(f"      - Average supply ratio: {summary.get('avg_supply_ratio', 0):.2%}")
                print(f"      - Can fully supply: {summary.get('can_fully_supply_percentage', 0):.1f}% of time")
                print(f"      - Total deficit: {summary.get('total_deficit_mwh', 0):.2f} MWh")
                print(f"      - Total surplus: {summary.get('total_surplus_mwh', 0):.2f} MWh")
            else:
                print(f"   ❌ Failed: {response.status_code}")
        except Exception as e:
            print(f"   ❌ Error: {e}")

    # Test 5: Test with custom historical data (simulated)
    print("\n5. Testing with custom historical data...")
    print("-" * 40)
    try:
        # Create simulated historical data
        # Shape: (lookback=10, H=28, W=6, C=16)
        np.random.seed(42)
        historical_data = np.random.rand(10, 28, 6, 16).astype(np.float32)

        payload = {
            "historical_data": historical_data.tolist(),
            "turbine_id": 5
        }

        response = requests.post(
            f"{base_url}/predict_wind_power",
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Success with custom data!")
            print(f"   - Predictions received for turbine {result.get('turbine_id', 'N/A')}")
            if 'predictions_kw' in result:
                print(f"   - Sample predictions: {result['predictions_kw'][:2]}")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Note: This may fail if model files are not properly configured")

    except Exception as e:
        print(f"❌ Error: {e}")

    print("\n" + "=" * 80)
    print("API Test Complete!")
    print("=" * 80)


def interactive_test(base_url="http://localhost:5001"):
    """Interactive testing mode"""
    print("\n=== Interactive Wind Power API Test ===\n")

    while True:
        print("\nOptions:")
        print("1. Check turbine status")
        print("2. Predict wind power (general)")
        print("3. Predict for specific turbine")
        print("4. Analyze datacenter supply")
        print("5. Run all tests")
        print("0. Exit")

        choice = input("\nSelect option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            response = requests.get(f"{base_url}/wind_turbine_status")
            print(json.dumps(response.json(), indent=2))

        elif choice == "2":
            hours = float(input("Hours ahead to predict (e.g., 1.5): ") or "1.5")
            response = requests.post(
                f"{base_url}/predict_wind_power",
                json={"hours_ahead": hours}
            )
            result = response.json()
            if 'total_farm_power_mw' in result:
                print(f"\nTotal farm power predictions (MW):")
                for i, power in enumerate(result['total_farm_power_mw']):
                    print(f"  Step {i+1}: {power:.2f} MW")

        elif choice == "3":
            turbine_id = int(input("Enter turbine ID (1-134): ") or "1")
            hours = float(input("Hours ahead (e.g., 0.5): ") or "0.5")
            response = requests.post(
                f"{base_url}/predict_wind_power",
                json={"turbine_id": turbine_id, "hours_ahead": hours}
            )
            result = response.json()
            print(f"\nPredictions for turbine {turbine_id}:")
            if 'predictions_kw' in result:
                for i, power in enumerate(result['predictions_kw']):
                    print(f"  Step {i+1}: {power:.2f} kW")

        elif choice == "4":
            dc_power = float(input("Datacenter power demand (MW, e.g., 10): ") or "10")
            hours = float(input("Hours ahead (e.g., 1.5): ") or "1.5")
            response = requests.post(
                f"{base_url}/predict_for_datacenter",
                json={"datacenter_power_mw": dc_power, "hours_ahead": hours}
            )
            result = response.json()
            if 'summary' in result:
                summary = result['summary']
                print(f"\nSupply Analysis for {dc_power} MW Datacenter:")
                print(f"  Average supply ratio: {summary['avg_supply_ratio']:.2%}")
                print(f"  Can fully supply: {summary['can_fully_supply_percentage']:.1f}% of time")
                print(f"  Total deficit: {summary['total_deficit_mwh']:.2f} MWh")
                print(f"  Total surplus: {summary['total_surplus_mwh']:.2f} MWh")

        elif choice == "5":
            test_wind_api(base_url)

        else:
            print("Invalid option")


if __name__ == "__main__":
    import sys

    # Get server URL from command line or use default
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5001"

    print("Wind Power Prediction API Tester")
    print(f"Server: {url}")
    print("\nMake sure the Flask server is running:")
    print("  python app_cli.py --port 5001")

    mode = input("\nSelect mode (1=Auto test, 2=Interactive): ").strip()

    if mode == "2":
        interactive_test(url)
    else:
        test_wind_api(url)

    print("\nDone!")