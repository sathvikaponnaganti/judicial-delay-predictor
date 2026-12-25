# Predicting Tomorrow's Justice, Today

AI-powered judicial case delay predictor and backlog dashboard (eCourts data, filings 2014-2017, Andhra Pradesh, Karnataka, Telangana).

## Run order
1. Extract cases_2014.csv ... cases_2017.csv (Development Data Lab) into data/
2. python src/build_multiyear.py 2014 2015 2016 2017
3. python src/aggregate_acts_multi.py
4. python src/train_final.py          (trains models, writes backlog and results tables)
5. python src/build_outcomes.py       (outcomes of similar cases)
6. python src/app.py                  (backend, port 5000)
7. cd dashboard && npm install && npm run dev   (dashboard, port 5173)

Optional: python src/decay_test.py and python src/audit_final.py reproduce the staleness test and the gender audit.

## Requirements
Python 3.13, Node.js, and the packages in requirements.txt.

## Notes
Data period: filings 2014-2017, outcomes to March 2020. Old 2018-only version is kept in old_2018_version/.

## Data and models
Raw data and trained models are not stored in this repository because of their size. Download the dataset from the Development Data Lab judicial data portal (Open Database License) and regenerate everything with the run order above.
