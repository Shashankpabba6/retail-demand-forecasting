.PHONY: backtest predict test
backtest:     ## 4-fold rolling-origin backtest -> reports/backtest.json + figures (~3 min)
	docker compose run --rm --build backtest
predict:      ## fit on everything, forecast the next 28 days
	docker compose run --rm predict
test:
	docker compose build backtest && docker compose run --rm tests
