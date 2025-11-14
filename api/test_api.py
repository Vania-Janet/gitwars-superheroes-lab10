#!/usr/bin/env python3
"""
Script de testing para verificar todos los endpoints de la API
"""

import requests
import json
import sys
import time


def test_health(base_url):
    """Test endpoint /health"""
    print("\n" + "="*60)
    print("TEST 1: /health")
    print("="*60)
    
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        assert response.status_code == 200, "Expected status 200"
        assert response.json()["status"] == "ok", "Expected status 'ok'"
        print("✓ Test passed")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def test_info(base_url):
    """Test endpoint /info"""
    print("\n" + "="*60)
    print("TEST 2: /info")
    print("="*60)
    
    try:
        response = requests.get(f"{base_url}/info", timeout=5)
        print(f"Status Code: {response.status_code}")
        data = response.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        
        assert response.status_code == 200, "Expected status 200"
        assert "team_name" in data, "Missing team_name"
        assert "model_type" in data, "Missing model_type"
        assert "best_hyperparameters" in data, "Missing best_hyperparameters"
        assert "rmse" in data, "Missing rmse"
        assert "features" in data, "Missing features"
        print("✓ Test passed")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def test_predict_valid(base_url):
    """Test endpoint /predict with valid data"""
    print("\n" + "="*60)
    print("TEST 3: /predict (valid data)")
    print("="*60)
    
    payload = {
        "features": {
            "intelligence": 50,
            "strength": 80,
            "speed": 60,
            "durability": 70,
            "combat": 55,
            "height_cm": 185,
            "weight_kg": 90
        }
    }
    
    print(f"Request: {json.dumps(payload, indent=2)}")
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        print(f"Status Code: {response.status_code}")
        data = response.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        
        assert response.status_code == 200, "Expected status 200"
        assert "power" in data, "Missing power in response"
        assert "model_type" in data, "Missing model_type in response"
        assert isinstance(data["power"], (int, float)), "power should be numeric"
        assert 0 <= data["power"] <= 100, "power should be in range [0, 100]"
        print("✓ Test passed")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def test_predict_edge_cases(base_url):
    """Test endpoint /predict with edge cases"""
    print("\n" + "="*60)
    print("TEST 4: /predict (edge cases)")
    print("="*60)
    
    test_cases = [
        {
            "name": "All zeros",
            "payload": {
                "features": {
                    "intelligence": 0,
                    "strength": 0,
                    "speed": 0,
                    "durability": 0,
                    "combat": 0,
                    "height_cm": 150,
                    "weight_kg": 50
                }
            }
        },
        {
            "name": "All max values",
            "payload": {
                "features": {
                    "intelligence": 100,
                    "strength": 100,
                    "speed": 100,
                    "durability": 100,
                    "combat": 100,
                    "height_cm": 250,
                    "weight_kg": 200
                }
            }
        },
        {
            "name": "Average values",
            "payload": {
                "features": {
                    "intelligence": 50,
                    "strength": 50,
                    "speed": 50,
                    "durability": 50,
                    "combat": 50,
                    "height_cm": 175,
                    "weight_kg": 75
                }
            }
        }
    ]
    
    passed = 0
    for test_case in test_cases:
        print(f"\n  {test_case['name']}:")
        try:
            response = requests.post(
                f"{base_url}/predict",
                json=test_case["payload"],
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            data = response.json()
            print(f"    Power prediction: {data['power']}")
            assert response.status_code == 200
            assert "power" in data
            passed += 1
        except Exception as e:
            print(f"    ✗ Failed: {e}")
    
    print(f"\n  {passed}/{len(test_cases)} edge case tests passed")
    return passed == len(test_cases)


def test_predict_invalid(base_url):
    """Test endpoint /predict with invalid data"""
    print("\n" + "="*60)
    print("TEST 5: /predict (invalid data)")
    print("="*60)
    
    invalid_payloads = [
        {
            "name": "Missing features",
            "payload": {"features": {"intelligence": 50}}
        },
        {
            "name": "Invalid type",
            "payload": {"features": {"intelligence": "high", "strength": 80}}
        },
        {
            "name": "Empty payload",
            "payload": {}
        }
    ]
    
    passed = 0
    for test in invalid_payloads:
        print(f"\n  {test['name']}:")
        try:
            response = requests.post(
                f"{base_url}/predict",
                json=test["payload"],
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            print(f"    Status Code: {response.status_code}")
            # Should return 4xx error
            assert response.status_code >= 400, "Expected error status"
            print(f"    ✓ Correctly rejected invalid data")
            passed += 1
        except AssertionError:
            print(f"    ✗ Should have rejected invalid data")
        except Exception as e:
            print(f"    ✗ Error: {e}")
    
    print(f"\n  {passed}/{len(invalid_payloads)} validation tests passed")
    return passed == len(invalid_payloads)


def test_docs(base_url):
    """Test if Swagger docs are available"""
    print("\n" + "="*60)
    print("TEST 6: Swagger Docs")
    print("="*60)
    
    try:
        response = requests.get(f"{base_url}/docs", timeout=5)
        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200, "Expected status 200"
        print(f"✓ Docs available at: {base_url}/docs")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def main():
    base_url = "http://localhost:8000"
    
    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + " "*15 + "API TESTING SUITE" + " "*26 + "║")
    print("╚" + "═"*58 + "╝")
    
    # Check if API is reachable
    print(f"\nChecking API at {base_url}...")
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        print("✓ API is reachable")
    except requests.exceptions.ConnectionError:
        print(f"✗ Cannot connect to API at {base_url}")
        print("  Make sure the API is running with: make run")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
    
    # Run all tests
    results = []
    results.append(("Health Check", test_health(base_url)))
    results.append(("Info Endpoint", test_info(base_url)))
    results.append(("Valid Prediction", test_predict_valid(base_url)))
    results.append(("Edge Cases", test_predict_edge_cases(base_url)))
    results.append(("Invalid Data Validation", test_predict_invalid(base_url)))
    results.append(("Swagger Docs", test_docs(base_url)))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
