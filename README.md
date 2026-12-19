# SIFSENTINEL
SIF Sentinel AI is an AI-powered industrial safety monitoring system that uses NLP and Machine Learning to analyze workplace safety reports, detect potential Serious Injury and Fatality (SIF) hazards, assess risk levels, and provide preventive recommendations. It supports dashboards, location tracking and safety alerts to improve workplace safety.

Detection of Serious Injury and Fatality (SIF) precursors using Artificial Intelligence and Natural Language Processing.

1. Project overview
2. 
SIF Sentinel AI is an AI-powered industrial safety monitoring and risk assessment system designed to identify dangerous workplace conditions before they lead to serious injuries or fatalities.

In industries such as oil and gas, manufacturing, construction and chemical processing, workers regularly encounter hazardous situations. Some hazards may not immediately cause an accident, but they can develop into serious incidents if they are not identified and controlled.

Traditional safety monitoring often depends on manual inspections and reports submitted by workers or supervisors. Identifying critical warning signs from a large number of reports can be difficult and time-consuming.

To address this problem, SIF Sentinel AI uses Natural Language Processing (NLP), Machine Learning and automated safety analysis to examine workplace incident reports, identify potential SIF hazards, assess risk and recommend preventive safety measures.
2. Main objectives
1. Early hazard detection: Identify dangerous workplace conditions from written safety reports.
2. SIF precursor identification: Detect conditions that could potentially lead to serious injuries or fatalities.
3. AI-based analysis: Apply NLP and Machine Learning techniques to understand safety-related text.
4. Risk assessment: Classify workplace risks into LOW, MEDIUM, HIGH and CRITICAL levels.
5. Preventive recommendations: Suggest appropriate safety controls to reduce identified risks.
6. Emergency notifications: Support SMS notifications through an external messaging service.
7. Location-based safety: Generate Google Maps directions to specified hazard locations.
8. Safety monitoring: Store reports and provide visual summaries of analyzed safety information.
3. How the system works
System workflow
1. Input safety report
   
   Worker or supervisor enters a workplace observation or incident description.
2. Text processing
   
   The system processes the report and identifies relevant safety-related phrases.
3. AI and ML analysis
   
   TF-IDF, Logistic Regression and additional rule-based/contextual analysis are used to identify potential hazards.
4. SIF detection
   
   The system checks whether the report contains potential Serious Injury or Fatality precursors.
5. Risk assessment
   
   The system evaluates the reported situation and produces a risk classification.
6. Safety recommendations
   
   Preventive actions are suggested based on the identified hazard.
7. Alert and monitoring
   
   Reports are stored, displayed in the dashboard and SMS notification functionality is available through configured credentials.

4. Technologies used
Technology	Purpose
Python	Main programming language
Streamlit	Interactive web dashboard
Machine Learning	Hazard classification
TF-IDF	Text feature extraction
Logistic Regression	Text classification
NLP	Understanding safety report descriptions
Pandas	Data processing
Plotly	Data visualization
JSON	Report storage
Fast2SMS API	SMS notifications
Google Maps	Location-based navigation
5. Major SIF hazard categories
The current project includes these hazard categories:
Confined Space


Working at Height


Electrical / LOTO


Lifting / Suspended Load


Vehicle / Mobile Equipment


Fire / Explosion


Hazardous Substance


Pressure / Stored Energy


Machinery / Moving Parts


Slip / Trip



6. Expected outcomes
- Early identification of potentially dangerous workplace conditions.
- Faster analysis of written safety reports.
- Better visibility of high-risk situations.
- Improved awareness of missing safety controls.
- Actionable preventive safety recommendations.
- Centralized safety-report monitoring.
7. What makes this project different?
Unlike a basic incident-reporting application, SIF Sentinel AI aims to analyze the actual meaning of workplace safety descriptions.

For example:

Input report:

"A worker entered a confined tank without gas testing and without a standby person."

Expected analysis:
- Hazard: Confined Space
- SIF potential: Yes
- Risk: High or Critical, depending on the analysis
- Recommendation: Stop entry, perform atmospheric testing and verify standby and rescue arrangements.
The system is intended to identify potential dangers before they develop into major workplace incidents.

Note: AI classifications are decision-support outputs and must be verified by qualified safety professionals before operational decisions are made.
