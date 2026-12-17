I am a university student building a data science pipeline for a course project. I need your help with the **data integration** stage.

**Task.** Binary classification: predict whether a US domestic flight arrives 15+ minutes late (BTS `ArrDel15`), using only information known before departure: schedule, airline, route, and the day's weather at the origin airport and, when available, the destination airport. Scope: 2018-01-01 to 2021-12-31, flights departing 15 US cities (18 airports). Weather wanted per flight: daily temperature (max/min/avg), precipitation, snow depth, wind speed and sea-level pressure.

**Sources already collected** (schemas and real sample rows are in the data context below):
1. BTS On-Time Performance (Marketing Carrier): one row per scheduled flight.
2. Meteostat daily weather (Kaggle "Global Daily Climate"): city-level stations, with a cities file giving each station's city, state and coordinates.
3. NOAA GHCN-Daily (Kaggle "Weather Dataset (US)"): station-level daily TMAX/TMIN/PRCP with station coordinates.
4. OurAirports `airports.csv`: airport names and coordinates.
5. Kaggle "Flight Delay and Causes": wanted only for airline code → airline name.
6. Kaggle "Flight Delay" (arvindnagaonkar): another flight table covering the same period.

**Please answer:**
1. Design the integration: which tables to build (entities, primary keys, foreign keys), and the exact join keys between every pair of sources.
2. How should each flight be matched to the weather at its origin airport and at its destination airport? Be precise about the station-matching rule and the date key.
3. Where can the two weather sources disagree or overlap, and how should conflicts be resolved?
4. What entity-resolution problems do you expect when joining these sources (names, codes, units, types, formats)? Point to concrete evidence in the sample rows where you can.
5. Should source 6 be used, and how? What would you check before trusting it?
6. Which checks would you run after integration to prove the joins are correct (row counts, key uniqueness, match rates, ...)?
7. Which functional dependencies would you expect to hold in the flight data, and how would you use them?

Answer in Markdown, with SQL or pandas snippets where they help. Say clearly when you are unsure.

---

{{CONTEXT}}
