.PHONY: all clean

all:
	python code/00_master.py

clean:
	rm -f data/raw/synthetic_cps_panel.csv data/derived/clean_panel.csv data/derived/data_audit.json
	rm -f output/tables/*.tex output/tables/*.csv output/tables/*.json output/figures/*.png
