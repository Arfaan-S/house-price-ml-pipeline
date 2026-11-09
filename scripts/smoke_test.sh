#!/usr/bin/env bash
# Smoke test for a running API. Usage: scripts/smoke_test.sh [base_url]
set -euo pipefail
URL="${1:-http://localhost:8000}"

echo "Waiting for $URL/health ..."
for i in $(seq 1 30); do
  if curl -sf "$URL/health" > /dev/null; then break; fi
  sleep 1
  if [ "$i" -eq 30 ]; then echo "API did not become healthy"; exit 1; fi
done

echo "Valid request:"
curl -sf -X POST "$URL/predict" -H "Content-Type: application/json" -d '{
  "longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
  "total_rooms": 880, "total_bedrooms": 129, "population": 322,
  "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY"
}' | tee /dev/stderr | grep -q predicted_median_house_value

echo
echo "Invalid request (expect HTTP 422):"
CODE=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$URL/predict" \
  -H "Content-Type: application/json" -d '{"longitude": 10, "latitude": 37.88}')
echo "$CODE"
[ "$CODE" = "422" ]
echo "Smoke test passed."
