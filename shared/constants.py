TRAIN = [
    ("confined space without gas testing and no standby person", "confined_space"),
    ("entered tank without atmospheric testing", "confined_space"),
    ("working at height without harness near an unprotected edge", "height"),
    ("roof work without fall protection", "height"),
    ("energized electrical panel opened without isolation", "electrical"),
    ("live electrical work without lockout tagout", "electrical"),
    ("crane lifted suspended load over workers", "lifting"),
    ("no exclusion zone under suspended load", "lifting"),
    ("vehicle reversing without a spotter near pedestrians", "vehicle"),
    ("forklift operating near pedestrians without segregation", "vehicle"),
    ("flammable vapor near welding hot work", "fire"),
    ("gas leak close to an ignition source", "fire"),
    ("toxic chemical fumes without respiratory protection", "chemical"),
    ("chemical leak in process area", "chemical"),
    ("high pressure line damaged and not isolated", "pressure"),
    ("compressed gas cylinder unsecured", "pressure"),
    ("machine guard removed while equipment was moving", "machinery"),
    ("worker reached into rotating machinery", "machinery"),
    ("oil spill caused slippery walking surface", "slip"),
    ("cables across a walkway created a trip hazard", "slip"),
]

LABELS = {
    "confined_space": "Confined Space",
    "height": "Working at Height",
    "electrical": "Electrical / LOTO",
    "lifting": "Lifting / Suspended Load",
    "vehicle": "Vehicle / Mobile Equipment",
    "fire": "Fire / Explosion",
    "chemical": "Hazardous Substance",
    "pressure": "Pressure / Stored Energy",
    "machinery": "Machinery / Moving Parts",
    "slip": "Slip / Trip"
}

SIF = {
    "confined_space": ["confined space", "without gas testing", "no gas test", "oxygen deficiency", "toxic gas", "no standby"],
    "height": ["working at height", "without harness", "no harness", "unprotected edge", "fall protection"],
    "electrical": ["energized", "live electrical", "without isolation", "lockout tagout", "loto"],
    "lifting": ["suspended load", "over workers", "no exclusion zone", "load above personnel"],
    "vehicle": ["reversing", "no spotter", "near pedestrians", "poor segregation"],
    "fire": ["flammable vapor", "gas leak", "hot work", "ignition source"],
    "chemical": ["toxic chemical", "chemical fumes", "chemical leak"],
    "pressure": ["high pressure", "stored energy", "pressure line", "compressed gas"],
    "machinery": ["machine guard removed", "rotating machinery", "moving machinery", "reached into"],
}

RECS = {
    "confined_space": ["Stop entry until controls are verified.", "Perform atmospheric testing before and during entry.", "Verify ventilation, attendant and rescue arrangements."],
    "height": ["Stop exposed work.", "Restore guardrails or approved fall protection.", "Inspect harness and anchor points."],
    "electrical": ["Stop work and isolate the energy source.", "Apply LOTO and verify zero energy.", "Use qualified personnel and suitable PPE."],
    "lifting": ["Stop the lift if people are in the drop zone.", "Barricade the exclusion zone.", "Verify rigging, equipment and load path."],
    "vehicle": ["Stop movement if segregation is inadequate.", "Separate pedestrians and vehicles.", "Use a trained spotter where required."],
    "fire": ["Stop hot work and remove ignition sources.", "Control/isolate the release.", "Verify atmosphere and hot-work controls before restart."],
    "chemical": ["Stop exposure and isolate the source when safe.", "Check SDS and exposure controls.", "Use suitable engineering controls and PPE."],
    "pressure": ["Keep people away from stored-energy exposure.", "Isolate/depressurize and verify zero energy.", "Use competent personnel."],
    "machinery": ["Stop and prevent unexpected restart.", "Restore guarding and isolate before intervention.", "Verify interlocks and emergency stops."]
}
