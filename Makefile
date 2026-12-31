.PHONY: install test inspect eda benchmark report
install:
	python -m pip install -e '.[dev]'
test:
	python -m pytest -q
inspect:
	python -m timeseries_ssl.cli inspect --config configs/phase_a.yaml
eda:
	python -m timeseries_ssl.cli eda --config configs/phase_a.yaml
benchmark:
	python -m timeseries_ssl.cli benchmark --config configs/phase_a.yaml
report:
	python -m timeseries_ssl.cli report --config configs/phase_a.yaml
