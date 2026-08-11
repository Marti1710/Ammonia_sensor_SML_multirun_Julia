# Machine Learning-Driven Gas Sensor Analysis for Ammonia Detection

I developed a data processing and machine learning pipeline in Julia to analyze experimental data from a gas sensor (Device 12) exposed to different concentrations of Ammonia (NH₃). 

### Key Features
* **Data Ingestion & Cleaning:** Automatically scans directories for Excel files, extracts gas concentration metadata (ppm) from filenames using regex, and standardizes numeric formatting.
* **Feature Engineering:** Extracts a matrix of 11 physical features per sample. Includes a custom function (`linear_intercept`) that performs localized linear regression around the point of maximum transconductance to accurately extract the sensor's threshold voltage ($V_{th}$).
* **Advanced Analytics:** Structures the extracted feature matrix to feed unsupervised learning models (`Clustering.jl`) and predictive models (`DecisionTree.jl`) to classify gas exposure levels.

This tool replaces manual curve-fitting with an automated, reproducible machine learning pipeline.
