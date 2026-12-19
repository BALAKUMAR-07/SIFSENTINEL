from pathlib import Path
import json
import os
import time

import joblib
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = BASE_DIR / "sif_model.joblib"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.joblib"


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_DIR / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


# ============================================================
# LOAD TRAINED SIF MODEL
# ============================================================

try:
    MODEL = joblib.load(MODEL_PATH)
    VECTORIZER = joblib.load(VECTORIZER_PATH)

    MODEL_READY = True
    MODEL_ERROR = ""

except Exception as e:
    MODEL = None
    VECTORIZER = None

    MODEL_READY = False
    MODEL_ERROR = str(e)


# ============================================================
# OPENROUTER CLIENT
# ============================================================

if OPENROUTER_API_KEY:

    try:

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
            timeout=30.0,
        )

        OPENROUTER_READY = True
        OPENROUTER_ERROR = ""

    except Exception as e:

        client = None
        OPENROUTER_READY = False
        OPENROUTER_ERROR = str(e)

else:

    client = None
    OPENROUTER_READY = False
    OPENROUTER_ERROR = (
        "OPENROUTER_API_KEY was not found in .env"
    )


# ============================================================
# LIFE-SAVING RULES
# ============================================================

LSR_NAMES = [
    "Bypassing Safety Controls",
    "Confined Space Entry",
    "Driving Safety",
    "Energy Isolation",
    "Hot Work Safety",
    "Line of Fire",
    "Safe Mechanical Lifting",
    "Toxic Gas Safety",
    "Work Authorization",
    "Working at Height",
    "Unknown",
]


# ============================================================
# DETERMINISTIC FALLBACK RULES
# ============================================================

LSR_RULES = {

    "Confined Space Entry": [
        "confined space",
        "confined area",
        "tank entry",
        "entered the tank",
        "inside the tank",
        "vessel entry",
        "entered the vessel",
        "inside the vessel",
        "standby person",
        "attendant",
        "oxygen deficiency",
    ],

    "Energy Isolation": [
        "loto",
        "lockout",
        "lock out",
        "tagout",
        "tag out",
        "lockout tagout",
        "lock out tag out",
        "isolation",
        "isolating",
        "isolated",
        "isolate",
        "energized",
        "still live",
        "live panel",
        "live electrical",
        "live circuit",
        "electrical panel",
        "electrical source",
        "power source",
        "power remained on",
        "power was still on",
        "power was not disconnected",
        "source remained energized",
        "de-energize",
        "deenergize",
    ],

    "Working at Height": [
        "working at height",
        "work at height",
        "elevated platform",
        "scaffold",
        "ladder",
        "fall protection",
        "fall arrest",
        "harness",
        "unprotected edge",
        "exposed edge",
        "risk of falling",
    ],

    "Line of Fire": [
        "line of fire",
        "suspended load",
        "struck by",
        "caught between",
        "caught-in",
        "drop zone",
        "swinging load",
        "load above personnel",
        "underneath the load",
        "standing below the load",
    ],

    "Driving Safety": [
        "driving",
        "vehicle",
        "forklift",
        "reversing",
        "reverse",
        "spotter",
        "pedestrian",
        "mobile equipment",
        "blind spot",
    ],

    "Safe Mechanical Lifting": [
        "crane",
        "rigging",
        "lifting",
        "lift plan",
        "load chart",
        "tag line",
        "overload",
        "lifting equipment",
    ],

    "Hot Work Safety": [
        "hot work",
        "welding",
        "grinding",
        "sparks",
        "ignition source",
        "flammable vapor",
        "cutting",
    ],

    "Toxic Gas Safety": [
        "toxic gas",
        "gas release",
        "h2s",
        "hydrogen sulfide",
        "toxic fumes",
        "gas leak",
    ],

    "Work Authorization": [
        "permit to work",
        "work permit",
        "work authorization",
        "permit required",
        "without a permit",
        "no permit",
    ],

    "Bypassing Safety Controls": [
        "bypass",
        "bypassed",
        "interlock",
        "guard removed",
        "safety device",
        "override",
        "defeated",
        "safety control removed",
    ],
}


# ============================================================
# FALLBACK RECOMMENDATIONS
# ============================================================

LSR_RECOMMENDATIONS = {

    "Confined Space Entry": [
        "Stop entry until required controls are verified.",
        "Perform atmospheric testing before and during entry.",
        "Verify ventilation, attendant and rescue arrangements.",
    ],

    "Energy Isolation": [
        "Stop work and isolate the energy source.",
        "Apply lockout/tagout and verify zero energy.",
        "Use qualified personnel and appropriate electrical controls.",
    ],

    "Working at Height": [
        "Stop exposed work.",
        "Restore guardrails or approved fall protection.",
        "Inspect harnesses and anchor points.",
    ],

    "Line of Fire": [
        "Remove personnel from the line-of-fire zone.",
        "Establish and enforce an exclusion zone.",
        "Control movement of loads and stored energy.",
    ],

    "Driving Safety": [
        "Stop movement if segregation is inadequate.",
        "Separate pedestrians and vehicles.",
        "Use a trained spotter where required.",
    ],

    "Safe Mechanical Lifting": [
        "Stop the lift if people are in the drop zone.",
        "Barricade the exclusion zone.",
        "Verify rigging, equipment and load path.",
    ],

    "Hot Work Safety": [
        "Stop hot work if required controls are missing.",
        "Remove or isolate ignition and flammable hazards.",
        "Verify atmosphere and hot-work controls before restart.",
    ],

    "Toxic Gas Safety": [
        "Stop exposure and move personnel to a safe area.",
        "Verify gas detection and ventilation controls.",
        "Use suitable respiratory and emergency controls.",
    ],

    "Work Authorization": [
        "Verify the required work authorization.",
        "Confirm permit conditions and control measures.",
        "Stop work if authorization requirements are not met.",
    ],

    "Bypassing Safety Controls": [
        "Stop the activity involving the bypassed control.",
        "Restore required safety devices or interlocks.",
        "Verify controls before restarting work.",
    ],
}


# ============================================================
# HELPERS
# ============================================================

def _safe_string(value):

    if value is None:
        return ""

    return str(value).strip()


def _safe_list(value):

    if not isinstance(value, list):
        return []

    return [
        str(item).strip()
        for item in value
        if str(item).strip()
    ]


# ============================================================
# TRAINED SIF MODEL
# ============================================================

def predict_sif(text):

    """
    Primary trained SIF classifier.

    0 = Non-SIF
    1 = SIF Potential
    """

    if not MODEL_READY:

        raise RuntimeError(
            "SIF model could not be loaded.\n"
            f"Model: {MODEL_PATH}\n"
            f"Vectorizer: {VECTORIZER_PATH}\n"
            f"Error: {MODEL_ERROR}"
        )

    text = _safe_string(text)

    if not text:
        return 0

    vector = VECTORIZER.transform([text])

    prediction = MODEL.predict(vector)[0]

    return int(prediction)


# ============================================================
# DETERMINISTIC LSR DETECTOR
# ============================================================

def detect(text):

    """
    Fallback safety-rule detector.

    Used for:
    - explicit safety evidence
    - fallback when LLM unavailable
    """

    text_lower = _safe_string(text).lower()

    if not text_lower:
        return []

    results = []

    for rule_name, phrases in LSR_RULES.items():

        hits = [
            phrase
            for phrase in phrases
            if phrase in text_lower
        ]

        if hits:

            results.append(
                {
                    "rule": rule_name,
                    "hits": hits,
                    "recommendations":
                        LSR_RECOMMENDATIONS.get(
                            rule_name,
                            []
                        ),
                }
            )

    # Context-aware fallback rules. These are important when the LLM is
    # unavailable: explicit control failures can still be interpreted
    # without turning harmless control activities into SIF events.
    contextual_rule_map = [
        ("Confined Space Entry", [
            ("confined space", "without gas testing"),
            ("confined space", "without gas test"),
            ("confined space", "no gas testing"),
            ("confined space", "no gas test"),
            ("vessel", "without gas testing"),
            ("tank", "without gas testing"),
        ]),
        ("Energy Isolation", [
            ("energized", "not isolated"),
            ("energized", "without isolation"),
            ("electrical panel", "not isolated"),
            ("electrical source", "not been isolated"),
            ("live panel", "maintenance"),
            ("live panel", "repair"),
        ]),
        ("Working at Height", [
            ("working at height", "without harness"),
            ("working at height", "without fall protection"),
        ]),
        ("Line of Fire", [
            ("suspended load", "worker"),
            ("suspended load", "personnel"),
        ]),
        ("Hot Work Safety", [
            ("hot work", "flammable"),
            ("hot work", "without permit"),
        ]),
        ("Toxic Gas Safety", [
            ("toxic gas", "exposure"),
            ("gas leak", "exposure"),
        ]),
        ("Driving Safety", [
            ("vehicle", "pedestrian"),
            ("forklift", "pedestrian"),
        ]),
    ]

    existing_rules = {item["rule"] for item in results}

    for rule_name, patterns in contextual_rule_map:
        matched = [
            f"{left} + {right}"
            for left, right in patterns
            if left in text_lower and right in text_lower
        ]

        if matched and rule_name not in existing_rules:
            results.append(
                {
                    "rule": rule_name,
                    "hits": matched,
                    "recommendations":
                        LSR_RECOMMENDATIONS.get(
                            rule_name,
                            []
                        ),
                }
            )

    return results


# ============================================================
# RECOMMENDATION HELPER
# ============================================================

def get_recommendations(lsr_matches):

    controls = []

    if not lsr_matches:
        return controls

    for match in lsr_matches:

        controls.extend(
            match.get(
                "recommendations",
                []
            )
        )

    return list(
        dict.fromkeys(
            controls
        )
    )


# ============================================================
# CONTEXT + SAFETY INTELLIGENCE
# ============================================================

# These patterns are deliberately conservative.  A safety term by itself
# is not treated as a SIF event; the surrounding context must indicate
# exposure, a failed control, or an actual incident.

CONTROL_PRESENT_PATTERNS = [
    "gas testing completed",
    "gas test completed",
    "completed gas testing",
    "completed gas test",
    "atmospheric testing completed",
    "atmosphere was checked",
    "atmosphere checked",
    "gas testing was performed",
    "gas test was performed",
    "gas testing was carried out",
    "gas test was carried out",
    "isolation was verified",
    "isolated and verified",
    "isolated before",
    "de-energized",
    "deenergized",
    "de-energized before",
    "deenergized before",
    "lockout/tagout applied",
    "lockout tagout applied",
    "loto applied",
    "zero energy verified",
    "harness was worn",
    "fall protection was provided",
    "guardrail was installed",
    "permit was obtained",
    "permit was approved",
]

CONTROL_MISSING_PATTERNS = [
    "without gas testing",
    "without gas test",
    "without atmospheric testing",
    "no gas testing",
    "no gas test",
    "gas testing was not performed",
    "gas testing was not completed",
    "gas test was not performed",
    "gas test was not completed",
    "atmospheric testing was not performed",
    "atmosphere was not checked",
    "without isolation",
    "without energy isolation",
    "without lockout",
    "without lockout/tagout",
    "no lockout",
    "no loto",
    "not isolated",
    "not been isolated",
    "was not isolated",
    "remained energized",
    "remained live",
    "still energized",
    "still live",
    "without a harness",
    "without fall protection",
    "no fall protection",
    "guardrail was missing",
    "permit was not obtained",
    "without a permit",
]

INCIDENT_PATTERNS = [
    "was injured", "were injured", "worker injured", "employee injured",
    "sustained an injury", "sustained injuries", "was hospitalized",
    "hospitalized", "fatality", "fatal", "died", "death",
    "was killed", "were killed", "accident occurred", "incident occurred",
    "accident happened", "incident happened", "injury occurred",
]

VAGUE_PATTERNS = [
    "unsafe situation", "unsafe condition", "unsafe activity",
    "unsafe practice", "something went wrong", "issue was observed",
    "problem was observed", "safety concern", "unsafe act",
]

# Explicit high-consequence combinations.  These are intentionally more
# specific than single-keyword rules.
CRITICAL_CONTEXT_PATTERNS = [
    ("live panel", "maintenance"),
    ("live panel", "repair"),
    ("energized", "not isolated"),
    ("energized", "not been isolated"),
    ("energized", "had not been isolated"),
    ("energized", "without isolation"),
    ("energized", "remained"),
    ("electrical panel", "not isolated"),
    ("electrical source", "not been isolated"),
    ("electrical", "without isolation"),
    ("maintenance", "live panel"),
    ("confined space", "without gas testing"),
    ("confined space", "without gas test"),
    ("confined space", "no gas testing"),
    ("confined space", "no gas test"),
    ("vessel", "without gas testing"),
    ("tank", "without gas testing"),
    ("confined space", "atmosphere was not checked"),
    ("working at height", "without harness"),
    ("working at height", "without fall protection"),
    ("unprotected edge", "fall"),
    ("suspended load", "worker"),
    ("suspended load", "personnel"),
    ("underneath the load", "worker"),
    ("hot work", "flammable"),
    ("hot work", "without permit"),
    ("toxic gas", "exposure"),
    ("gas leak", "exposure"),
    ("vehicle", "pedestrian"),
    ("forklift", "pedestrian"),
    ("bypass", "safety control"),

    # Ignition-source + gas context. A field observation such as
    # "the flame is near the gas chamber" should not be treated as vague
    # merely because it does not use the words "leak" or "exposure".
    ("flame", "gas chamber"),
    ("flame", "gas area"),
    ("flame", "gas line"),
    ("flame", "gas cylinder"),
    ("flame", "gas leak"),
    ("open flame", "gas"),
    ("ignition source", "gas"),
    ("spark", "gas"),
    ("sparks", "gas"),
    ("hot work", "gas"),
]


def _contains_any(text, phrases):
    return any(phrase in text for phrase in phrases)


def _incident_status(text_lower):
    if _contains_any(text_lower, INCIDENT_PATTERNS):
        return "HISTORICAL INCIDENT"
    return "CURRENT / POTENTIAL OBSERVATION"


def _control_status(text_lower):
    present = _contains_any(text_lower, CONTROL_PRESENT_PATTERNS)
    missing = _contains_any(text_lower, CONTROL_MISSING_PATTERNS)

    # Explicit failure wins over a generic positive phrase.
    if missing:
        return "MISSING / INADEQUATE"
    if present:
        return "PRESENT"
    return "NOT ESTABLISHED"


def _critical_context_hits(text_lower):
    hits = []
    for left, right in CRITICAL_CONTEXT_PATTERNS:
        if left in text_lower and right in text_lower:
            hits.append(f"{left} + {right}")
    return hits


def _contextual_safety_analysis(report_text):
    text_lower = report_text.lower()
    incident_status = _incident_status(text_lower)
    control_status = _control_status(text_lower)
    critical_hits = _critical_context_hits(text_lower)
    vague = len(text_lower.split()) < 8 or _contains_any(text_lower, VAGUE_PATTERNS)

    # A report with a named control but no exposure/failure is not enough
    # evidence to declare SIF merely because a safety keyword is present.
    control_only = (
        control_status == "PRESENT"
        and not critical_hits
        and incident_status != "HISTORICAL INCIDENT"
    )

    return {
        "incident_status": incident_status,
        "control_status": control_status,
        "critical_context_hits": critical_hits,
        "vague": vague,
        "control_only": control_only,
    }


def _contextual_fallback_details(context):
    """Return grounded fallback details when the semantic model is unavailable."""
    hits = context.get("critical_context_hits", [])
    if not hits:
        return "Unknown", [], [], []

    text = " ".join(hits)

    if "confined space" in text or "vessel" in text or "tank" in text:
        return (
            "Confined Space Entry",
            ["Potential hazardous atmosphere during confined-space entry"],
            ["Atmospheric/gas testing before entry"],
            hits,
        )

    if "live panel" in text or "energized" in text or "electrical" in text:
        return (
            "Energy Isolation",
            ["Exposure to energized electrical energy"],
            ["Energy isolation / lockout-tagout and verification"],
            hits,
        )

    if "working at height" in text or "unprotected edge" in text:
        return (
            "Working at Height",
            ["Fall exposure"],
            ["Approved fall protection / edge protection"],
            hits,
        )

    if "suspended load" in text or "underneath the load" in text:
        return (
            "Line of Fire",
            ["Struck-by / dropped-load exposure"],
            ["Exclusion zone and personnel segregation"],
            hits,
        )

    if "hot work" in text:
        return (
            "Hot Work Safety",
            ["Ignition / fire exposure"],
            ["Hot-work authorization and ignition/flammable controls"],
            hits,
        )

    if "toxic gas" in text or "gas leak" in text:
        return (
            "Toxic Gas Safety",
            ["Toxic-gas exposure"],
            ["Gas detection, ventilation and exposure controls"],
            hits,
        )

    if "vehicle" in text or "forklift" in text:
        return (
            "Driving Safety",
            ["Vehicle-pedestrian interaction"],
            ["Pedestrian/vehicle segregation"],
            hits,
        )

    return "Unknown", [], [], hits


def _safe_context_overrides(ml_prediction, semantic, fallback_matches, report_text):
    """Apply conservative contextual corrections around the trained model."""
    context = _contextual_safety_analysis(report_text)
    text_lower = report_text.lower()

    lsr = semantic.get("life_saving_rule", "Unknown")
    hazards = _safe_list(semantic.get("hazards"))
    missing_controls = _safe_list(semantic.get("missing_controls"))
    evidence = _safe_list(semantic.get("evidence"))

    # Strong explicit dangerous combinations override a false negative.
    if context["critical_context_hits"]:
        return 1, context, "EXPLICIT HIGH-CONSEQUENCE CONTEXT"

    # A clear completed control should override a keyword-driven false
    # positive when there is no actual exposure or failed control.
    if context["control_only"]:
        return 0, context, "CONTROL PRESENT / NO SIF EXPOSURE ESTABLISHED"

    # Very vague text should never be promoted to SIF solely because the
    # classifier or a broad semantic label fired.
    if context["vague"] and not hazards and not missing_controls and not evidence:
        return 0, context, "INSUFFICIENT EVIDENCE"

    # If semantic analysis explicitly says the control is missing and gives
    # a supported hazard/evidence, it can rescue a false-negative ML result.
    if (
        context["control_status"] == "MISSING / INADEQUATE"
        and (hazards or evidence or lsr != "Unknown")
    ):
        return 1, context, "MISSING CONTROL + SUPPORTED SAFETY EVIDENCE"

    return int(ml_prediction), context, "ML BASELINE + SEMANTIC REVIEW"


# ============================================================
# LLM SEMANTIC ANALYSIS
# ============================================================

def analyze_semantically(report_text):

    """
    Semantic understanding of natural-language safety reports.

    The LLM:
    - interprets wording
    - identifies hazards
    - identifies missing controls
    - selects an LSR
    - extracts supporting evidence
    - produces explanation/action

    Retry is used because free-model availability can vary.
    """

    empty_result = {
        "hazards": [],
        "missing_controls": [],
        "life_saving_rule": "Unknown",
        "evidence": [],
        "explanation": "",
        "recommended_action": "",
        "llm_available": False,
        "llm_error": "",
    }

    report_text = _safe_string(
        report_text
    )

    if not report_text:

        empty_result["llm_error"] = (
            "Empty safety report."
        )

        return empty_result

    if not OPENROUTER_READY:

        empty_result["llm_error"] = (
            OPENROUTER_ERROR
        )

        return empty_result


    system_prompt = """
You are an industrial HSE safety-report analysis assistant.

Understand the meaning of a safety report written in ordinary
human language. Do not depend on exact keywords.

Identify only information supported by the report.

Return:

1. hazards
2. missing_controls
3. life_saving_rule
4. evidence
5. explanation
6. recommended_action
7. incident_status
8. incident_type
9. historical_incident
10. historical_severity
11. historical_factors
12. consequences
13. lessons_learned
14. missing_information

Allowed Life-Saving Rules:

- Bypassing Safety Controls
- Confined Space Entry
- Driving Safety
- Energy Isolation
- Hot Work Safety
- Line of Fire
- Safe Mechanical Lifting
- Toxic Gas Safety
- Work Authorization
- Working at Height
- Unknown

Important rules:

- Understand paraphrases and natural wording.
- Do not invent facts.
- Do not infer a specific hazard without evidence.
- Do not exaggerate severity.
- Use "Unknown" when the report is too vague.
- Evidence must be directly grounded in the report.
- Missing controls must actually be absent, bypassed,
  or inadequate according to the report.
- A completed safety control is NOT a hazard. For example,
  "worker completed gas testing" does not by itself indicate SIF.
- Distinguish "control performed" from "control missing".
- Distinguish an actual hazard/exposure from a safety activity or
  verification step.
- Analyze temporal meaning: historical/already occurred, current/ongoing,
  potential/future hazard, near miss, routine safety activity, or unclear.
- Choose incident_status from: HISTORICAL INCIDENT, CURRENT / ONGOING INCIDENT,
  POTENTIAL HAZARD, NEAR MISS, ROUTINE / NORMAL SAFETY ACTIVITY, or UNCLEAR.
- Distinguish historical severity from current operational risk.
- For a historical event, do not assign current risk merely from its
  historical consequences.
- If an accident/injury/fatality has already occurred, describe it as an
  already-occurred incident and focus on causes, failed controls,
  consequences and recurrence prevention; do not pretend to predict it.
- Never label a report current simply because it contains severe words.
- If the report is too vague to establish a specific hazard or failed
  control, use "Unknown" and do not manufacture details.
- If only a control/activity is described, do not infer the associated
  hazard.
- Evidence must support the final decision.
- Keep hazards concise.
- Keep missing controls concise.
- Keep explanation concise.
- Give one practical recommended action.
- Return ONLY JSON.
"""


    user_prompt = f"""
Analyze this safety report:

{report_text}

Return exactly this JSON object:

{{
    "hazards": [],
    "missing_controls": [],
    "life_saving_rule": "Unknown",
    "evidence": [],
    "explanation": "",
    "recommended_action": "",
    "incident_status": "UNCLEAR",
    "incident_type": "Unknown",
    "historical_incident": "No reliable match",
    "historical_severity": "Not established",
    "historical_factors": [],
    "consequences": [],
    "lessons_learned": [],
    "missing_information": []
}}
"""


    last_error = ""


    # --------------------------------------------------------
    # Retry up to 2 times
    # --------------------------------------------------------

    for attempt in range(2):

        try:

            response = client.chat.completions.create(

                model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),

                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },

                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],

                temperature=0.1,

                max_tokens=500,
            )


            raw = _safe_string(
                response.choices[0]
                .message
                .content
            )


            if not raw:

                raise ValueError(
                    "LLM returned an empty response."
                )


            # ------------------------------------------------
            # Remove markdown code fences
            # ------------------------------------------------

            if raw.startswith("```json"):
                raw = raw[7:]

            elif raw.startswith("```"):
                raw = raw[3:]

            if raw.endswith("```"):
                raw = raw[:-3]

            raw = raw.strip()


            # ------------------------------------------------
            # Parse JSON
            # ------------------------------------------------

            data = json.loads(raw)


            # ------------------------------------------------
            # Normalize
            # ------------------------------------------------

            hazards = _safe_list(
                data.get("hazards")
            )

            missing_controls = _safe_list(
                data.get(
                    "missing_controls"
                )
            )

            evidence = _safe_list(
                data.get("evidence")
            )

            explanation = _safe_string(
                data.get("explanation")
            )

            recommended_action = _safe_string(
                data.get(
                    "recommended_action"
                )
            )

            # Optional higher-level fields. Older/free models may omit some
            # of these; deterministic logic below supplies safe defaults.
            incident_status = _safe_string(
                data.get("incident_status", "UNCLEAR")
            ) or "UNCLEAR"
            incident_type = _safe_string(
                data.get("incident_type", "Unknown")
            ) or "Unknown"
            historical_incident = _safe_string(
                data.get("historical_incident", "No reliable match")
            ) or "No reliable match"
            historical_severity = _safe_string(
                data.get("historical_severity", "Not established")
            ) or "Not established"
            historical_factors = _safe_list(
                data.get("historical_factors")
            )
            consequences = _safe_list(
                data.get("consequences")
            )
            lessons_learned = _safe_list(
                data.get("lessons_learned")
            )
            missing_information = _safe_list(
                data.get("missing_information")
            )

            lsr = _safe_string(
                data.get(
                    "life_saving_rule",
                    "Unknown"
                )
            )


            # ------------------------------------------------
            # Validate LSR
            # ------------------------------------------------

            if lsr not in LSR_NAMES:

                lsr = "Unknown"


            # ------------------------------------------------
            # Remove generic hallucinated hazard labels
            # ------------------------------------------------

            generic_hazards = {
                "unsafe situation",
                "unspecified unsafe situation",
                "general unsafe condition",
                "unknown hazard",
                "unspecified hazard",
            }


            hazards = [
                item
                for item in hazards
                if item.lower().strip()
                not in generic_hazards
            ]


            # ------------------------------------------------
            # Require real supporting information
            # ------------------------------------------------

            useful_signals = (
                len(hazards)
                + len(missing_controls)
                + len(evidence)
            )


            if (
                lsr != "Unknown"
                and useful_signals == 0
            ):

                lsr = "Unknown"


            return {

                "hazards":
                    hazards,

                "missing_controls":
                    missing_controls,

                "life_saving_rule":
                    lsr,

                "evidence":
                    evidence,

                "explanation":
                    explanation,

                "recommended_action":
                    recommended_action,

                "incident_status":
                    incident_status,
                "incident_type":
                    incident_type,
                "historical_incident":
                    historical_incident,
                "historical_severity":
                    historical_severity,
                "historical_factors":
                    historical_factors,
                "consequences":
                    consequences,
                "lessons_learned":
                    lessons_learned,
                "missing_information":
                    missing_information,

                "llm_available":
                    True,

                "llm_error":
                    "",
            }


        except Exception as e:

            last_error = str(e)
            error_text = last_error.lower()

            # OpenRouter free-model quota/rate-limit errors are account-level
            # limits, not an application/model bug. Do not waste a second
            # request; the deterministic safety layer remains active.
            if (
                "429" in error_text
                or "rate limit" in error_text
                or "free-models-per-day" in error_text
            ):
                last_error = (
                    "Optional semantic LLM quota/rate limit reached on OpenRouter. "
                    "Deterministic safety intelligence remains active. "
                    "Set OPENROUTER_MODEL to another model or use a funded OpenRouter key "
                    "to re-enable the semantic layer."
                )
                break

            # Small pause before retry for transient non-quota failures.
            if attempt == 0:
                time.sleep(1)


    # --------------------------------------------------------
    # Complete LLM failure
    # --------------------------------------------------------

    return {

        "hazards": [],

        "missing_controls": [],

        "life_saving_rule":
            "Unknown",

        "evidence": [],

        "explanation": "",

        "recommended_action": "",

        "llm_available":
            False,

        "llm_error":
            last_error or
            "Semantic analysis failed.",
    }



# ============================================================
# REFINED CONTEXT / TEMPORAL / HISTORICAL INTELLIGENCE
# ============================================================

# Distinctive, well-known industrial incident signatures.
# These are used conservatively: a match requires multiple pieces of
# distinctive evidence, or an explicit incident name.
HISTORICAL_SIGNATURES = {
    "Bhopal Gas Tragedy": {
        "aliases": ["bhopal", "methyl isocyanate", "mic storage", "union carbide"],
        "signals": [
            "water entered", "runaway reaction", "toxic gas", "toxic gas leak",
            "toxic gas release", "gas release", "pesticide plant",
            "pesticide factory", "pesticide storage", "pesticide unit",
            "workers were exposed", "worker exposure", "mass exposure",
            "mass casualties", "nearby communities", "surrounding communities",
            "chemical storage unit", "methyl isocyanate release",
        ],
        "type": "Major industrial chemical disaster",
        "severity": "Catastrophic",
        "factors": [
            "Water contamination of methyl isocyanate storage.",
            "Runaway exothermic chemical reaction and toxic-gas release.",
            "Process-safety and containment deficiencies.",
            "Safety-system and emergency-preparedness deficiencies.",
        ],
        "consequences": [
            "Large-scale fatalities and injuries.",
            "Long-term health impacts and environmental consequences.",
        ],
        "lessons": [
            "Strengthen process safety management and hazardous-chemical containment.",
            "Maintain critical safety systems and emergency preparedness.",
            "Improve monitoring, maintenance and escalation of abnormal process conditions.",
        ],
    },
    "Deepwater Horizon": {
        "aliases": ["deepwater horizon", "macondo", "blowout preventer"],
        "signals": ["oil rig", "well blowout", "well-control failure", "blowout protection", "blowout preventer", "explosion", "fire", "gulf of mexico", "offshore drilling", "deepwater well"],
        "type": "Offshore drilling / well-control disaster",
        "severity": "Catastrophic",
        "factors": [
            "Loss of well-control barriers and uncontrolled hydrocarbon release.",
            "Failure or ineffective verification of critical well-control safeguards.",
            "Escalation of a hydrocarbon release into explosion and fire.",
        ],
        "consequences": [
            "Worker fatalities and injuries.",
            "Major offshore fire and extensive environmental damage from oil release.",
        ],
        "lessons": [
            "Strengthen well-control barriers and independent verification.",
            "Improve process-safety decision making, emergency response and barrier management.",
        ],
    },
    "Chernobyl Disaster": {
        "aliases": ["chernobyl", "chornobyl", "reactor 4", "reactor four"],
        "signals": ["reactor", "nuclear", "explosion", "radiation release", "reactor test", "loss of coolant"],
        "type": "Nuclear power plant accident",
        "severity": "Catastrophic",
        "factors": [
            "Unstable reactor operating conditions during a test.",
            "Reactor design and operating-control vulnerabilities.",
            "Inadequate safety management and emergency response.",
        ],
        "consequences": [
            "Immediate fatalities and radiation exposure.",
            "Large-scale radioactive contamination and long-term health/environmental impacts.",
        ],
        "lessons": [
            "Strengthen reactor safety systems, operating discipline and emergency response.",
            "Use independent safety oversight and a robust safety culture.",
        ],
    },
    "Piper Alpha Disaster": {
        "aliases": ["piper alpha"],
        "signals": ["offshore platform", "oil platform", "gas explosion", "gas release", "major explosion", "permit to work", "permit information", "shift handover", "handover", "offshore oil production"],
        "type": "Offshore oil-platform disaster",
        "severity": "Catastrophic",
        "factors": [
            "Hydrocarbon release followed by ignition and rapid escalation of fire.",
            "Permit-to-work and shift handover/control communication failures.",
            "Inadequate isolation and emergency response arrangements.",
        ],
        "consequences": [
            "Large loss of life on the offshore platform.",
            "Extensive fire and destruction of the installation.",
        ],
        "lessons": [
            "Strengthen permit-to-work handover and process-safety controls.",
            "Control hydrocarbon isolation, emergency response and personnel accountability.",
        ],
    },
    "Texas City Refinery Explosion": {
        "aliases": ["texas city refinery", "texas city explosion", "bp texas city"],
        "signals": ["refinery", "raffinate", "isomerization", "explosion", "hydrocarbon", "refinery startup", "process unit"],
        "type": "Refinery process-safety disaster",
        "severity": "Catastrophic",
        "factors": [
            "Hydrocarbon release during refinery startup and process instability.",
            "Process-safety management and startup-control weaknesses.",
            "Inadequate hazard management around the process unit and occupied areas.",
        ],
        "consequences": [
            "Worker fatalities and injuries.",
            "Major refinery explosion, fire and significant operational disruption.",
        ],
        "lessons": [
            "Strengthen process-safety management, startup controls and hazard review.",
            "Improve alarm management, siting, operating discipline and operator decision support.",
        ],
    },
    "Fukushima Daiichi Accident": {
        "aliases": ["fukushima", "fukushima daiichi"],
        "signals": ["tsunami", "nuclear plant", "nuclear facility", "reactor", "loss of power", "lost essential power", "power failure", "cooling failure", "cooling systems", "emergency cooling"],
        "type": "Nuclear power plant accident",
        "severity": "Catastrophic",
        "factors": [
            "Extreme external event caused loss of essential power and cooling capability.",
            "Backup power and cooling systems were overwhelmed or unavailable.",
            "Escalating loss of cooling led to severe reactor conditions.",
        ],
        "consequences": [
            "Severe reactor damage and radioactive releases.",
            "Large-scale evacuation, disruption and long-term environmental consequences.",
        ],
        "lessons": [
            "Design for extreme external hazards and loss of essential services.",
            "Strengthen backup power, emergency cooling and crisis response.",
        ],
    },
}

CURRENT_CUES = [
    "currently", "right now", "at present", "ongoing", "continues",
    "today", "this shift", "this morning", "this afternoon", "tonight",
    "is leaking", "are leaking", "is occurring", "is happening",
    "is exposed", "are exposed", "is working", "are working",
    "remain exposed", "remains energized", "still live", "still energized",
]

# Officer-observation wording is common in field reports. These cues are
# treated as current only when there is no explicit historical/time anchor.
OBSERVATION_CUES = [
    "observed", "was observed", "were observed", "detected", "was detected",
    "were detected", "found", "was found", "were found", "noticed",
    "was noticed", "were noticed", "noted", "was noted", "were noted",
    "present at the site", "present in the area",
]

PAST_CUES = [
    "in 19", "in 20", "last year", "last month", "years ago",
    "previously", "historically", "formerly", "occurred in",
    "happened in", "was reported in", "was caused by",
]

NEAR_MISS_CUES = [
    "near miss", "nearmiss", "nearly", "almost fell", "almost struck",
    "narrowly avoided", "regained balance", "no injury occurred",
    "without injury", "before anyone was hurt",
]

ACTUAL_INCIDENT_CUES = [
    "was injured", "were injured", "worker injured", "employee injured",
    "sustained an injury", "sustained injuries", "was hospitalized",
    "hospitalized", "fatality", "fatal", "was killed", "were killed",
    "died", "death", "accident occurred", "incident occurred",
    "accident happened", "incident happened", "injury occurred",
    "explosion occurred", "explosion happened", "fire broke out",
    "fire occurred", "release occurred", "release happened",
    "experienced an explosion", "experienced a fire",
    "experienced a release", "resulted in an explosion",
]

HISTORICAL_FRAMING_CUES = [
    "case study", "historical incident", "historical event", "past incident",
    "disaster in", "tragedy in", "accident in", "occurred in 19",
    "occurred in 20", "happened in 19", "happened in 20",
    "in 19", "in 20", "years ago", "decades ago",
    "lessons learned", "is widely known as", "became a major case study",
]

ROUTINE_ACTIVITY_CUES = [
    "completed", "successfully completed", "performed", "carried out",
    "verified", "confirmed", "checked", "inspected", "tested",
    "obtained", "approved", "installed", "maintained",
]

def _historical_match(text_lower):
    best_name = "No reliable match"
    best_score = 0
    best_meta = {}

    for name, meta in HISTORICAL_SIGNATURES.items():
        alias_hits = sum(1 for p in meta["aliases"] if p in text_lower)
        signal_hits = sum(1 for p in meta["signals"] if p in text_lower)
        score = alias_hits * 3 + signal_hits
        if score > best_score:
            best_score = score
            best_name = name
            best_meta = meta

    # A named incident is strong. For an unnamed officer observation, the
    # model should still surface a possible historical resemblance when
    # multiple characteristic clues appear together. This is intentionally
    # still conservative: we do not assert a match from one generic hazard.
    if best_score >= 3:
        return best_name, "HIGH" if best_score >= 5 else "MEDIUM", best_meta

    # Bhopal-specific descriptive fingerprint. This catches case-study-like
    # observations even when the officer never writes the word "Bhopal".
    # Require at least two independent clue families before surfacing it.
    bhopal = HISTORICAL_SIGNATURES.get("Bhopal Gas Tragedy", {})
    if bhopal:
        has_pesticide = _contains_any(
            text_lower,
            ["pesticide", "pesticide plant", "pesticide factory", "pesticide storage"]
        )
        has_toxic_release = _contains_any(
            text_lower,
            [
                "toxic gas leak", "toxic gas release", "toxic gas",
                "gas leak", "gas release", "chemical release"
            ]
        )
        has_exposure = _contains_any(
            text_lower,
            [
                "workers were exposed", "worker exposure", "people were exposed",
                "community exposure", "nearby communities", "surrounding communities"
            ]
        )
        has_mic_or_reaction = _contains_any(
            text_lower,
            ["methyl isocyanate", "runaway reaction", "water entered", "contamination entered", "contamination entered the storage"]
        )

        clue_count = sum(
            [has_pesticide, has_toxic_release, has_exposure, has_mic_or_reaction]
        )
        if clue_count >= 2:
            return "Bhopal Gas Tragedy", "MEDIUM", bhopal

    return "No reliable match", "NONE", {}

def _incident_status(text_lower):
    # IMPORTANT: a historical-case match is contextual intelligence, not an
    # automatic override of the officer's current observation. Current/near-
    # miss/actual-incident wording must take priority when present.
    has_current = _contains_any(text_lower, CURRENT_CUES)
    has_past = _contains_any(text_lower, PAST_CUES)
    has_near_miss = _contains_any(text_lower, NEAR_MISS_CUES)
    event_words = ["explosion", "fire", "release", "blowout", "spill", "collision", "collapse", "fatality"]
    event_verb_words = ["experienced", "occurred", "happened", "resulted in", "followed by", "was released", "were released"]
    has_event_phrase = (
        any(v in text_lower for v in event_verb_words)
        and any(e in text_lower for e in event_words)
    )
    has_actual = _contains_any(text_lower, ACTUAL_INCIDENT_CUES) or has_event_phrase
    has_observation = _contains_any(text_lower, OBSERVATION_CUES)
    historical_name, _, _ = _historical_match(text_lower)

    if has_near_miss:
        return "NEAR MISS"

    if has_current:
        return "CURRENT / ONGOING INCIDENT"

    # A completed safety-control statement such as
    # "workers completed gas testing" may contain the word "detected" in a
    # negative/successful statement. Do not let that turn into an incident.
    routine_control_statement = (
        _contains_any(text_lower, ROUTINE_ACTIVITY_CUES)
        and _contains_any(text_lower, CONTROL_PRESENT_PATTERNS)
        and not _contains_any(text_lower, HAZARD_CUES)
    )
    if routine_control_statement:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"

    # A field observation such as "toxic gas leak was observed near the tank"
    # is treated as an operational observation unless the sentence clearly
    # anchors the event in the past. It must also contain a concrete hazard
    # cue; this keeps vague observations and successful safety checks from
    # being promoted.
    if (
        has_observation
        and not has_past
        and _contains_any(text_lower, HAZARD_CUES)
    ):
        return "CURRENT / ONGOING INCIDENT"

    if has_actual:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"

    if historical_name != "No reliable match":
        return "HISTORICAL INCIDENT"

    if has_past:
        return "HISTORICAL / PAST EVENT"

    return "POTENTIAL / ROUTINE OBSERVATION"

def _control_status(text_lower):
    present = _contains_any(text_lower, CONTROL_PRESENT_PATTERNS)
    missing = _contains_any(text_lower, CONTROL_MISSING_PATTERNS)

    if missing:
        return "MISSING / INADEQUATE"
    if present:
        return "PRESENT"
    return "NOT ESTABLISHED"

def _critical_context_hits(text_lower):
    hits = []

    # Use existing multi-signal patterns.
    for left, right in CRITICAL_CONTEXT_PATTERNS:
        if left in text_lower and right in text_lower:
            hits.append(f"{left} + {right}")

    # Additional paraphrase combinations.
    paraphrase_patterns = [
        (["confined", "vessel", "tank"], ["without gas", "no gas", "gas test was not", "atmosphere was not"]),
        (["electrical", "energized", "live"], ["without isolation", "not isolated", "remained live", "remained energized"]),
        (["height", "elevated", "scaffold", "ladder"], ["without harness", "without fall", "unprotected edge"]),
        (["suspended load", "crane", "load"], ["worker below", "personnel below", "standing underneath", "underneath"]),
        (["hot work", "welding", "grinding"], ["flammable", "combustible", "without permit"]),
        (["toxic gas", "gas leak", "h2s", "hydrogen sulfide"], ["exposure", "exposed", "worker exposed"]),
    ]

    # Short officer observations can omit words such as “leak”, “exposure”
    # or “ignition source” even though the observation itself is a real
    # hazard signal. In process/oil-and-gas environments, an unexplained
    # flame/fire observed in a work area deserves immediate HSE review.
    # These patterns are intentionally phrase/context based rather than
    # treating every occurrence of the word “flame” as SIF.
    direct_ignition_observations = [
        "flame seen",
        "flame observed",
        "flame noticed",
        "open flame seen",
        "open flame observed",
        "flame in the workplace",
        "flame in workplace",
        "flame in the work area",
        "flame in work area",
        "flame near the process area",
        "flame near process area",
        "fire seen in workplace",
        "fire observed in workplace",
        "fire in the workplace",
        "fire in workplace",
        "fire in the work area",
        "fire observed in the work area",
    ]
    if any(pattern in text_lower for pattern in direct_ignition_observations):
        hits.append("uncontrolled flame/fire observed in work area")
    for left_group, right_group in paraphrase_patterns:
        if _contains_any(text_lower, left_group) and _contains_any(text_lower, right_group):
            hits.append("contextual high-consequence combination")

    return list(dict.fromkeys(hits))

def _contextual_safety_analysis(report_text):
    text_lower = _safe_string(report_text).lower()
    incident_status = _incident_status(text_lower)
    control_status = _control_status(text_lower)
    critical_hits = _critical_context_hits(text_lower)
    historical_name, historical_confidence, historical_meta = _historical_match(text_lower)

    words = text_lower.split()
    vague = (
        len(words) < 6
        or _contains_any(text_lower, [
            "unsafe situation",
            "unsafe condition",
            "unsafe activity",
            "unsafe practice",
            "something went wrong",
            "issue was observed",
            "problem was observed",
            "safety concern",
            "unsafe act",
        ])
    )

    # A control-only statement should not be promoted merely because it names
    # a safety control.
    control_only = (
        control_status == "PRESENT"
        and not critical_hits
        and incident_status not in {
            "HISTORICAL INCIDENT",
            "ACTUAL INCIDENT — ALREADY OCCURRED",
            "CURRENT / ONGOING INCIDENT",
            "NEAR MISS",
        }
    )

    routine_signal = (
        _contains_any(text_lower, ROUTINE_ACTIVITY_CUES)
        and not _contains_any(text_lower, CONTROL_MISSING_PATTERNS)
    )

    return {
        "incident_status": incident_status,
        "control_status": control_status,
        "critical_context_hits": critical_hits,
        "vague": vague,
        "control_only": control_only,
        "routine_signal": routine_signal,
        "historical_name": historical_name,
        "historical_confidence": historical_confidence,
        "historical_meta": historical_meta,
    }

def _safe_context_overrides(ml_prediction, semantic, fallback_matches, report_text):
    context = _contextual_safety_analysis(report_text)

    hazards = _safe_list(semantic.get("hazards"))
    missing_controls = _safe_list(semantic.get("missing_controls"))
    evidence = _safe_list(semantic.get("evidence"))
    lsr = semantic.get("life_saving_rule", "Unknown")

    # Strong contextual evidence rescues ML false negatives.
    if context["critical_context_hits"]:
        return 1, context, "EXPLICIT HIGH-CONSEQUENCE CONTEXT"

    # Completed controls protect against keyword-driven false positives.
    if context["control_only"]:
        return 0, context, "CONTROL PRESENT / NO SIF EXPOSURE ESTABLISHED"

    # Short but concrete flame/fire observations must not be discarded as
    # vague. The deterministic event layer recognizes these phrases even when
    # the optional semantic LLM is unavailable or rate-limited.
    direct_ignition_observations = [
        "flame seen", "flame observed", "flame noticed",
        "open flame seen", "open flame observed",
        "flame in the workplace", "flame in workplace",
        "flame in the work area", "flame in work area",
        "fire seen in workplace", "fire observed in workplace",
        "fire in the workplace", "fire in workplace",
        "fire in the work area", "fire observed in the work area",
    ]
    if any(pattern in report_text.lower() for pattern in direct_ignition_observations):
        return 1, context, "DIRECT IGNITION / FIRE OBSERVATION"

    # Vague text without grounded safety evidence must remain uncertain.
    if context["vague"] and not hazards and not missing_controls and not evidence:
        return 0, context, "INSUFFICIENT EVIDENCE"

    # A clear missing-control report with grounded evidence can rescue a false
    # negative, but a generic control mention cannot.
    if (
        context["control_status"] == "MISSING / INADEQUATE"
        and (hazards or evidence or lsr != "Unknown")
    ):
        return 1, context, "MISSING CONTROL + SUPPORTED SAFETY EVIDENCE"

    # Historical or already-occurred events are not prospective predictions.
    if context["incident_status"] in {
        "HISTORICAL INCIDENT",
        "ACTUAL INCIDENT — ALREADY OCCURRED",
        "NEAR MISS",
    }:
        return int(ml_prediction), context, "EVENT STATUS REQUIRES INCIDENT ANALYSIS"

    return int(ml_prediction), context, "ML BASELINE + SEMANTIC REVIEW"

# ============================================================
# FINAL HYBRID ANALYSIS
# ============================================================



# Hazard/activity cues used to distinguish a completed control from an actual
# exposure. These are intentionally broad only when combined with context.
HAZARD_CUES = [
    "leak", "leaking", "exposure", "exposed", "release", "released",
    "unsafe", "energized", "live", "unprotected", "without",
    "failed", "failure", "malfunction", "damaged", "crack",
    "spill", "fire", "smoke", "explosion", "toxic", "fall",
    "struck", "caught", "collapse", "overload", "bypass",
]

POTENTIAL_CUES = [
    "could", "may", "might", "potential", "risk of", "could lead",
    "could cause", "possible", "threat", "vulnerable", "at risk",
]

def _status_from_text(text_lower, context_hint=None):
    """Determine event status while keeping historical intelligence additive."""
    historical_name, _, _ = _historical_match(text_lower)
    has_current = _contains_any(text_lower, CURRENT_CUES)
    has_past = _contains_any(text_lower, PAST_CUES)
    has_near_miss = _contains_any(text_lower, NEAR_MISS_CUES)
    has_observation = _contains_any(text_lower, OBSERVATION_CUES)
    has_historical_frame = _contains_any(text_lower, HISTORICAL_FRAMING_CUES)

    event_words = ["explosion", "fire", "release", "blowout", "spill", "collision", "collapse", "fatality"]
    event_verb_words = ["experienced", "occurred", "happened", "resulted in", "followed by", "was released", "were released"]
    has_actual = _contains_any(text_lower, ACTUAL_INCIDENT_CUES) or (
        any(v in text_lower for v in event_verb_words)
        and any(e in text_lower for e in event_words)
    )

    if has_near_miss:
        return "NEAR MISS"

    # Present-tense wording always wins for operational observations.
    if has_current:
        return "CURRENT / ONGOING INCIDENT"

    routine_control_statement = (
        _contains_any(text_lower, ROUTINE_ACTIVITY_CUES)
        and _contains_any(text_lower, CONTROL_PRESENT_PATTERNS)
        and not _contains_any(text_lower, HAZARD_CUES)
    )
    if routine_control_statement:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"

    # Observer wording such as "a leak was observed" is operational.
    if (
        has_observation
        and not has_past
        and not has_historical_frame
        and _contains_any(text_lower, HAZARD_CUES)
    ):
        return "CURRENT / ONGOING INCIDENT"

    # A clearly dated / case-study narrative is historical.
    if has_historical_frame or has_past:
        return "HISTORICAL INCIDENT"

    # Actual events without historical framing should still receive a full
    # safety/risk assessment even when a historical signature also matches.
    if has_actual:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"

    # Explicit ignition-source + gas context is a concrete operational hazard
    # even when the report is short and does not say "leak" or "exposure".
    ignition_words = ["flame", "open flame", "ignition source", "spark", "sparks"]
    gas_words = ["gas chamber", "gas area", "gas line", "gas cylinder", "gas", "flammable vapor"]
    ignition_gas_hazard = (
        any(word in text_lower for word in ignition_words)
        and any(word in text_lower for word in gas_words)
    )
    if ignition_gas_hazard:
        return "CURRENT / ONGOING INCIDENT"

    # A short field observation such as "flame seen in the workplace" is not
    # the same as an unspecified/vague report. The observer has identified a
    # concrete ignition/fire condition that requires immediate HSE review.
    direct_ignition_observations = [
        "flame seen", "flame observed", "flame noticed",
        "open flame seen", "open flame observed",
        "flame in the workplace", "flame in workplace",
        "flame in the work area", "flame in work area",
        "fire seen in workplace", "fire observed in workplace",
        "fire in the workplace", "fire in workplace",
        "fire in the work area", "fire observed in the work area",
    ]
    if any(pattern in text_lower for pattern in direct_ignition_observations):
        return "CURRENT / ONGOING INCIDENT"

    # Unnamed case-study-like text may still have historical context. When it
    # also contains a concrete hazard, keep it operationally risk-assessable.
    if historical_name != "No reliable match":
        if _contains_any(text_lower, HAZARD_CUES):
            return "POTENTIAL HAZARD"
        return "HISTORICAL INCIDENT"

    if _contains_any(text_lower, POTENTIAL_CUES) and _contains_any(text_lower, HAZARD_CUES):
        return "POTENTIAL HAZARD"

    if len(text_lower.split()) < 6 or _contains_any(text_lower, VAGUE_PATTERNS):
        return "UNCLEAR"

    if _contains_any(text_lower, HAZARD_CUES):
        return "POTENTIAL HAZARD"

    return "UNCLEAR"

def _contextual_safety_analysis(report_text):
    text_lower = _safe_string(report_text).lower()
    incident_status = _status_from_text(text_lower)
    control_status = _control_status(text_lower)
    critical_hits = _critical_context_hits(text_lower)
    historical_name, historical_confidence, historical_meta = _historical_match(text_lower)

    vague = incident_status == "UNCLEAR"
    hazard_cue_present = _contains_any(text_lower, HAZARD_CUES)

    control_only = (
        control_status == "PRESENT"
        and not critical_hits
        and not hazard_cue_present
        and incident_status in {
            "ROUTINE / NORMAL SAFETY ACTIVITY",
            "UNCLEAR",
        }
    )

    return {
        "incident_status": incident_status,
        "control_status": control_status,
        "critical_context_hits": critical_hits,
        "vague": vague,
        "control_only": control_only,
        "routine_signal": incident_status == "ROUTINE / NORMAL SAFETY ACTIVITY",
        "hazard_cue_present": hazard_cue_present,
        "historical_name": historical_name,
        "historical_confidence": historical_confidence,
        "historical_meta": historical_meta,
    }

def _deterministic_event_details(report_text, context, incident_status):
    """Build grounded hazard/LSR/action details when semantic LLM output is unavailable or sparse."""
    text_lower = report_text.lower()
    hazards = []
    missing_controls = []
    evidence = []
    lsr = "Unknown"
    action = ""

    # Reuse explicit LSR detector first.
    detected = detect(report_text)
    if detected:
        lsr = detected[0].get("rule", "Unknown")

    if context.get("critical_context_hits"):
        fb_lsr, fb_hazards, fb_controls, fb_evidence = _contextual_fallback_details(context)
        if lsr == "Unknown":
            lsr = fb_lsr
        hazards.extend(fb_hazards)
        missing_controls.extend(fb_controls)
        evidence.extend(fb_evidence)

    # Historical signature-specific context: keep the case useful even when
    # the optional semantic LLM is unavailable or rate-limited.
    historical_name = context.get("historical_name", "No reliable match")
    historical_hazard_map = {
        "Bhopal Gas Tragedy": (
            "Toxic chemical release and worker/community exposure",
            "Unknown",
            "Secure the release source, move personnel to a safe area and initiate chemical emergency response.",
        ),
        "Deepwater Horizon": (
            "Uncontrolled well/hydrocarbon release with explosion and fire exposure",
            "Unknown",
            "Secure the affected well/process area, isolate where feasible and initiate emergency well-control and HSE response.",
        ),
        "Chernobyl Disaster": (
            "Severe reactor/process event with radioactive-release exposure",
            "Unknown",
            "Secure the affected area and follow the site nuclear emergency response and radiation-protection plan.",
        ),
        "Piper Alpha Disaster": (
            "Hydrocarbon release and offshore fire/explosion exposure",
            "Unknown",
            "Stop affected hydrocarbon operations, verify isolation/permit controls and initiate offshore emergency response.",
        ),
        "Texas City Refinery Explosion": (
            "Hydrocarbon release and refinery explosion/process-safety exposure",
            "Unknown",
            "Stop affected startup/process operations, isolate the source and initiate refinery HSE incident response.",
        ),
        "Fukushima Daiichi Accident": (
            "Severe reactor conditions caused by loss of essential power/cooling",
            "Unknown",
            "Secure the affected facility and follow the emergency power, cooling and nuclear response plan.",
        ),
    }
    if historical_name in historical_hazard_map and not hazards:
        hz, hist_lsr, hist_action = historical_hazard_map[historical_name]
        hazards.append(hz)
        if lsr == "Unknown" and hist_lsr != "Unknown":
            lsr = hist_lsr
        if not action:
            action = hist_action

    # Ignition-source + gas observation. Keep the interpretation grounded: the
    # report establishes an ignition hazard near a gas source, but does not by
    # itself prove a leak or worker exposure.
    ignition_words = ["flame", "open flame", "ignition source", "spark", "sparks"]
    gas_words = ["gas chamber", "gas area", "gas line", "gas cylinder", "gas", "flammable vapor"]
    if (
        any(word in text_lower for word in ignition_words)
        and any(word in text_lower for word in gas_words)
        and not hazards
    ):
        lsr = "Hot Work Safety" if lsr == "Unknown" else lsr
        hazards.append("Ignition source located near a gas/flammable-gas area")
        evidence.append("Observed proximity between flame/ignition source and gas-related area")
        if not action:
            action = "Remove the ignition source, secure the gas area and verify atmosphere/process controls before work continues."

    # Direct field observation of a flame/fire in a work area is a concrete
    # ignition/fire hazard even when the report contains only a few words.
    # Do not invent a gas leak or chemical exposure that was not reported.
    direct_ignition_observations = [
        "flame seen", "flame observed", "flame noticed",
        "open flame seen", "open flame observed",
        "flame in the workplace", "flame in workplace",
        "flame in the work area", "flame in work area",
        "fire seen in workplace", "fire observed in workplace",
        "fire in the workplace", "fire in workplace",
        "fire in the work area", "fire observed in the work area",
    ]
    if any(pattern in text_lower for pattern in direct_ignition_observations) and not hazards:
        lsr = "Hot Work Safety" if lsr == "Unknown" else lsr
        hazards.append("Uncontrolled flame/fire observed in a work area")
        evidence.append("Direct field observation of flame/fire in the workplace")
        if not action:
            action = "Stop or secure the affected activity, remove the ignition source where safe, and have HSE verify fire/flammable-material controls before work continues."

    # Broader actual-event / historical-case evidence.
    if not hazards and _contains_any(text_lower, [
        "explosion", "blast", "fire", "hydrocarbon release", "hydrocarbon material was released",
        "well blowout", "gas release", "toxic gas", "radiation release", "reactor",
        "tsunami", "loss of power", "cooling failure", "oil spill",
    ]):
        hazards.append("High-consequence process-safety event or hazardous energy release")

    if not evidence and (_contains_any(text_lower, HAZARD_CUES) or incident_status in {
        "ACTUAL INCIDENT — ALREADY OCCURRED", "CURRENT / ONGOING INCIDENT", "NEAR MISS"
    }):
        evidence.append("Observed/reported hazardous event in the submitted narrative")

    if not missing_controls and context.get("control_status") == "MISSING / INADEQUATE":
        missing_controls.append("Required safety control(s) were reported as absent or inadequate")

    if incident_status in {"ACTUAL INCIDENT — ALREADY OCCURRED", "CURRENT / ONGOING INCIDENT", "NEAR MISS"}:
        if lsr in LSR_RECOMMENDATIONS:
            action = LSR_RECOMMENDATIONS[lsr][0]
        elif "refinery" in text_lower or "hydrocarbon" in text_lower:
            action = "Stop affected operations, isolate the hydrocarbon/process source and initiate HSE incident response."
        elif "nuclear" in text_lower or "reactor" in text_lower:
            action = "Secure the affected area, follow the site emergency plan and escalate to the designated emergency/HSE response team."
        else:
            action = "Stop or secure the affected activity and have a competent HSE team verify controls before continuation."

    return lsr, hazards, missing_controls, evidence, action


def analyze_report(report_text):
    """
    Complete production-oriented safety intelligence pipeline.

    Stages:
        1. Trained TF-IDF + Linear SVM baseline
        2. LLM semantic interpretation
        3. Deterministic safety rules
        4. Context / control / temporal analysis
        5. Historical incident matching
        6. Conservative final SIF decision
        7. Evidence sufficiency + confidence
    """
    report_text = _safe_string(report_text)
    text_lower = report_text.lower()

    if not report_text:
        return {
            "sif_prediction": 0,
            "ml_prediction": 0,
            "life_saving_rule": "Unknown",
            "hazards": [],
            "missing_controls": [],
            "evidence": [],
            "explanation": "No safety report was provided.",
            "recommended_action": "Enter a safety report for analysis.",
            "incident_status": "UNKNOWN",
            "incident_type": "Unknown",
            "historical_incident": "No reliable match",
            "historical_severity": "Not established",
            "historical_factors": [],
            "consequences": [],
            "lessons_learned": [],
            "missing_information": [],
            "control_status": "NOT ESTABLISHED",
            "evidence_sufficiency": "LIMITED",
            "confidence": 0,
            "decision_basis": "EMPTY REPORT",
            "context_hits": [],
            "llm_available": False,
            "llm_error": "Empty safety report.",
        }

    # 1. Trained ML baseline
    ml_prediction = predict_sif(report_text)

    # 2. Semantic interpretation
    semantic = analyze_semantically(report_text)

    # 3. Deterministic detection
    fallback_matches = detect(report_text)

    # 4. Basic semantic fields
    lsr = _safe_string(semantic.get("life_saving_rule", "Unknown")) or "Unknown"
    hazards = _safe_list(semantic.get("hazards"))
    missing_controls = _safe_list(semantic.get("missing_controls"))
    evidence = _safe_list(semantic.get("evidence"))
    explanation = _safe_string(semantic.get("explanation"))
    recommended_action = _safe_string(semantic.get("recommended_action"))

    # 4.5 Deterministic enrichment: semantic LLM may be unavailable/rate-limited.
    # Never leave a clearly described incident empty just because the optional
    # semantic layer failed.
    # 5. Contextual intelligence
    final_prediction, context, decision_basis = _safe_context_overrides(
        ml_prediction,
        semantic,
        fallback_matches,
        report_text,
    )

    incident_status = context["incident_status"]
    control_status = context["control_status"]

    fb_lsr, fb_hazards, fb_controls, fb_evidence, fb_action = _deterministic_event_details(
        report_text, context, incident_status
    )
    if lsr == "Unknown" and fb_lsr != "Unknown":
        lsr = fb_lsr
    if not hazards:
        hazards.extend(fb_hazards)
    if not missing_controls:
        missing_controls.extend(fb_controls)
    if not evidence:
        evidence.extend(fb_evidence)
    if not recommended_action and fb_action:
        recommended_action = fb_action

    # 6. Historical incident matching
    historical_name = context["historical_name"]
    historical_confidence = context["historical_confidence"]
    historical_meta = context["historical_meta"]

    semantic_historical_name = _safe_string(
        semantic.get("historical_incident", "No reliable match")
    )
    if (
        historical_name == "No reliable match"
        and semantic_historical_name
        and semantic_historical_name.lower()
        not in {"no reliable match", "unknown"}
    ):
        # Keep LLM match only when it provides some explicit evidence.
        if evidence:
            historical_name = semantic_historical_name
            historical_confidence = "MEDIUM"

    # 7. LSR fallback
    if lsr == "Unknown" and fallback_matches:
        lsr = fallback_matches[0]["rule"]

    # 8. Context-specific fallback details
    if context["critical_context_hits"]:
        (
            fb_lsr,
            fb_hazards,
            fb_controls,
            fb_evidence,
        ) = _contextual_fallback_details(context)

        if lsr == "Unknown" and fb_lsr != "Unknown":
            lsr = fb_lsr

        if not hazards:
            hazards.extend(fb_hazards)

        if not missing_controls:
            missing_controls.extend(fb_controls)

        if not evidence:
            evidence.extend(fb_evidence)

    # 9. Do not expose Confined Space simply because "gas testing" appears.
    if (
        lsr == "Confined Space Entry"
        and control_status == "PRESENT"
        and not context["critical_context_hits"]
        and incident_status
        not in {"HISTORICAL INCIDENT", "ACTUAL INCIDENT — ALREADY OCCURRED"}
    ):
        lsr = "Unknown"

    # 10. Safe-control protection
    if (
        context["control_only"]
        and incident_status
        not in {"HISTORICAL INCIDENT", "ACTUAL INCIDENT — ALREADY OCCURRED", "NEAR MISS"}
    ):
        final_prediction = 0
        lsr = "Unknown"
        hazards = []
        missing_controls = []
        evidence = []
        decision_basis = "CONTROL PRESENT / NO SIF EXPOSURE ESTABLISHED"

    # 11. Near miss handling
    if incident_status == "NEAR MISS" and context["critical_context_hits"]:
        final_prediction = 1
        decision_basis = "NEAR MISS + HIGH-CONSEQUENCE EXPOSURE"

    # 11.5 Conservative ML false-positive guard
    # A standalone TF-IDF/SVM positive is not enough to call a report SIF when
    # there is no grounded hazard, failed control, high-consequence context or
    # actual incident evidence.
    grounded_safety_signal = bool(
        context["critical_context_hits"]
        or missing_controls
        or hazards
        or evidence
    )

    if (
        ml_prediction == 1
        and final_prediction == 1
        and not grounded_safety_signal
        and incident_status in {
            "UNCLEAR",
            "POTENTIAL HAZARD",
            "ROUTINE / NORMAL SAFETY ACTIVITY",
            "NEAR MISS",
        }
    ):
        final_prediction = 0
        decision_basis = "ML SIGNAL WITHOUT SUFFICIENT SAFETY EVIDENCE"

    # 12. Historical / already-occurred handling
    # Historical matching adds case-study intelligence, but NEVER forces a
    # zero/no-SIF result. The safety assessment continues to use the evidence
    # in the report. For a pure historical case with no present-day exposure
    # evidence, current operational risk remains "not established" rather than
    # being reported as zero.
    if incident_status in {
        "HISTORICAL INCIDENT",
        "ACTUAL INCIDENT — ALREADY OCCURRED",
        "HISTORICAL / PAST EVENT",
    }:
        grounded_event_evidence = bool(
            context["critical_context_hits"]
            or missing_controls
            or hazards
            or evidence
            or _contains_any(text_lower, HAZARD_CUES)
            or ml_prediction == 1
        )

        if incident_status == "HISTORICAL INCIDENT":
            # Pure case-study/history: preserve historical severity separately
            # and do not convert its past consequences into present site risk.
            final_prediction = 0
            decision_basis = (
                "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"
            )
        elif grounded_event_evidence:
            # Actual/past event described in the report: it is still a serious
            # safety signal for HSE review. Historical matching is additive.
            final_prediction = 1
            decision_basis = "ACTUAL EVENT + GROUNDED SAFETY EVIDENCE"
        else:
            final_prediction = int(ml_prediction)
            decision_basis = "ALREADY-OCCURRED EVENT — LIMITED SIF EVIDENCE"

    # 13. Missing information
    missing_information = _safe_list(
        semantic.get("missing_information")
    )

    text_lower = report_text.lower()

    if not missing_information:
        if context["vague"]:
            missing_information = [
                "Task/activity being performed",
                "Specific hazard or exposure",
                "Control measures in place",
                "Whether workers were exposed",
            ]
        elif control_status == "PRESENT":
            missing_information = [
                "Measured reading or verification result, where applicable",
                "Control validity/effectiveness",
                "Whether workers were actually exposed",
            ]
        elif final_prediction == 0 and not hazards and not evidence:
            missing_information = [
                "Specific task, hazard or exposure details"
            ]

    # 14. Historical outputs from curated signature or LLM
    incident_type = _safe_string(
        semantic.get("incident_type", "Unknown")
    ) or "Unknown"

    historical_severity = _safe_string(
        semantic.get("historical_severity", "Not established")
    ) or "Not established"

    historical_factors = _safe_list(
        semantic.get("historical_factors")
    )
    consequences = _safe_list(
        semantic.get("consequences")
    )
    lessons_learned = _safe_list(
        semantic.get("lessons_learned")
    )

    if historical_name != "No reliable match" and historical_meta:
        incident_type = historical_meta.get("type", incident_type)
        historical_severity = historical_meta.get("severity", historical_severity)
        if not historical_factors:
            historical_factors = historical_meta.get("factors", [])
        if not consequences:
            consequences = historical_meta.get("consequences", [])
        if not lessons_learned:
            lessons_learned = historical_meta.get("lessons", [])

    # 15. Guard against unsupported historical certainty.
    if historical_confidence == "NONE":
        historical_name = "No reliable match"
        historical_severity = "Not established"

    # 16. Fallback explanation/action
    if not explanation:
        if incident_status == "HISTORICAL INCIDENT":
            explanation = (
                f"The report describes an already-occurred event"
                + (
                    f" consistent with {historical_name}."
                    if historical_name != "No reliable match"
                    else "."
                )
                + " Historical severity is kept separate from current operational risk."
            )
        elif context["control_only"]:
            explanation = (
                "The report describes a completed safety control. "
                "No current SIF exposure is established from this statement alone."
            )
        elif context["vague"]:
            explanation = (
                "The report is too limited to establish a specific "
                "hazard, exposure or failed control."
            )
        elif lsr != "Unknown" and evidence:
            explanation = (
                "The report contains grounded safety indicators "
                f"associated with {lsr}."
            )
        else:
            explanation = (
                "The available text does not provide enough specific "
                "evidence for a detailed SIF interpretation."
            )

    if not recommended_action:
        recommendations = LSR_RECOMMENDATIONS.get(lsr, [])
        if recommendations:
            recommended_action = recommendations[0]
        elif incident_status in {
            "HISTORICAL INCIDENT",
            "ACTUAL INCIDENT — ALREADY OCCURRED",
            "HISTORICAL / PAST EVENT",
        }:
            recommended_action = (
                "Review contributing causes, failed controls and "
                "recurrence-prevention actions before considering current site risk."
            )
        elif context["vague"]:
            recommended_action = (
                "Collect the missing task, hazard, exposure and control "
                "details before assigning a higher risk priority."
            )
        else:
            recommended_action = (
                "Have a competent HSE person review the task and verify "
                "the applicable safety controls before work continues."
            )

    # 17. Evidence sufficiency
    if context["critical_context_hits"]:
        evidence_sufficiency = "STRONG"
    elif context["vague"] and not (hazards or missing_controls or evidence):
        evidence_sufficiency = "LIMITED"
    elif evidence or hazards or missing_controls:
        evidence_sufficiency = "MODERATE"
    else:
        evidence_sufficiency = "LIMITED"

    # 18. Conservative confidence score. This is NOT probability of an accident.
    confidence = 40
    if evidence:
        confidence += 15
    if hazards:
        confidence += 10
    if missing_controls:
        confidence += 10
    if context["critical_context_hits"]:
        confidence += 20
    if context["control_only"]:
        confidence += 10
    if context["vague"]:
        confidence -= 25
    if semantic.get("llm_available", False):
        confidence += 5

    confidence = max(20, min(98, confidence))

    # Explicitly downgrade confidence for "control only" reports.
    if context["control_only"]:
        confidence = min(confidence, 80)

    # 19. Separate current operational risk from the seriousness of a matched
    # historical event. This prevents a historical case study from becoming a
    # misleading "0 risk" result while also avoiding the claim that its past
    # severity is today's site risk.
    if incident_status == "HISTORICAL INCIDENT":
        # Pure historical/case-study text does not establish present-day site
        # risk. Its historical priority/severity is shown separately.
        current_risk_score = None
    else:
        direct_ignition_observation = any(
            pattern in text_lower
            for pattern in [
                "flame seen", "flame observed", "flame noticed",
                "open flame seen", "open flame observed",
                "flame in the workplace", "flame in workplace",
                "flame in the work area", "flame in work area",
                "fire seen in workplace", "fire observed in workplace",
                "fire in the workplace", "fire in workplace",
                "fire in the work area", "fire observed in the work area",
            ]
        )
        gas_context = any(
            phrase in text_lower
            for phrase in [
                "gas chamber", "gas area", "gas line", "gas cylinder",
                "gas leak", "gas release", "flammable vapor"
            ]
        )
        current_risk_score = (
            95 if final_prediction == 1 and context["critical_context_hits"] and (
                gas_context or not direct_ignition_observation
            )
            else 85 if final_prediction == 1 and direct_ignition_observation
            else 90 if final_prediction == 1 and incident_status == "ACTUAL INCIDENT — ALREADY OCCURRED"
            else 85 if final_prediction == 1 and (missing_controls or hazards or evidence)
            else 50 if final_prediction == 1
            else 20
        )

    current_risk_level = (
        "CRITICAL" if current_risk_score is not None and current_risk_score >= 90
        else "HIGH" if current_risk_score is not None and current_risk_score >= 75
        else "MEDIUM" if current_risk_score is not None and current_risk_score >= 45
        else "LOW" if current_risk_score is not None
        else "NOT ESTABLISHED"
    )

    historical_risk_score = None
    historical_risk_level = "NOT ESTABLISHED"
    if historical_name != "No reliable match":
        severity_lower = historical_severity.lower()
        if "catastrophic" in severity_lower:
            historical_risk_score = 95
            historical_risk_level = "CRITICAL"
        elif "major" in severity_lower or "severe" in severity_lower:
            historical_risk_score = 85
            historical_risk_level = "HIGH"
        elif historical_severity not in {"", "Not established", "Unknown"}:
            historical_risk_score = 70
            historical_risk_level = "HIGH"

    # 20. Return the complete structured result.
    return {
        "sif_prediction": int(final_prediction),
        "ml_prediction": int(ml_prediction),
        "life_saving_rule": lsr,
        "hazards": hazards,
        "missing_controls": missing_controls,
        "evidence": evidence,
        "explanation": explanation,
        "recommended_action": recommended_action,
        "incident_status": incident_status,
        "incident_type": incident_type,
        "historical_incident": historical_name,
        "historical_match_confidence": historical_confidence,
        "historical_severity": historical_severity,
        "historical_factors": historical_factors,
        "consequences": consequences,
        "lessons_learned": lessons_learned,
        "missing_information": missing_information,
        "control_status": control_status,
        "evidence_sufficiency": evidence_sufficiency,
        "confidence": confidence,
        "decision_basis": decision_basis,
        "context_hits": context["critical_context_hits"],
        "risk_score_hint": current_risk_score,
        "risk_level_hint": current_risk_level,
        "current_risk_score": current_risk_score,
        "current_risk_level": current_risk_level,
        "historical_risk_score": historical_risk_score,
        "historical_risk_level": historical_risk_level,
        "llm_available": semantic.get("llm_available", False),
        "llm_error": semantic.get("llm_error", ""),
    }


# ============================================================================
# FINAL HAZARD-ROBUSTNESS / NATURAL-LANGUAGE SAFETY LAYER
# ============================================================================
# This layer sits on top of the existing full pipeline.  It is deliberately
# additive: the trained ML model, semantic layer, historical intelligence,
# LSR detector, HSE queue fields, and previous context logic are preserved.
#
# Goal:
#   A field observer should not need to know the "right" safety keywords.
#   Short, imperfect, ordinary-language observations should still produce a
#   useful safety interpretation when the text contains a concrete danger.
# ============================================================================

import re as _re
from difflib import SequenceMatcher as _SequenceMatcher


ROBUST_HAZARD_FAMILIES = {
    "FIRE / IGNITION": {
        "strong": [
            "fire", "flame", "open flame", "burning", "smoke", "spark",
            "sparks", "ignition source", "ignition", "blaze", "burning material",
        ],
        "context": ["gas", "gas chamber", "hydrocarbon", "fuel", "flammable", "vapor", "oil", "chemical"],
        "lsr": "Hot Work Safety",
        "action": "Stop or secure the affected activity, remove ignition sources where safe, and verify fire/flammable-material controls before work continues.",
    },
    "TOXIC GAS / CHEMICAL": {
        "strong": [
            "gas leak", "gas release", "toxic gas", "toxic fumes", "chemical leak",
            "chemical release", "fumes", "vapour", "vapor", "h2s", "hydrogen sulfide",
            "ammonia leak", "chlorine leak", "poisonous gas", "gas exposure",
        ],
        "context": ["gas", "chemical", "tank", "vessel", "process", "pesticide", "exposed", "breathing"],
        "lsr": "Toxic Gas Safety",
        "action": "Stop exposure, move personnel to a safe area, isolate the source where safe, and verify gas detection/ventilation and emergency controls.",
    },
    "ELECTRICAL ENERGY": {
        "strong": [
            "live wire", "live cable", "live panel", "energized panel", "energised panel",
            "energized equipment", "energised equipment", "electric shock", "electrical shock",
            "exposed wire", "exposed cable", "bare wire", "bare cable", "electrical arc",
            "arc flash", "short circuit", "power is on", "power remained on", "still live",
        ],
        "context": ["electrical", "electric", "panel", "cable", "wire", "voltage", "power", "energized", "energised", "current"],
        "lsr": "Energy Isolation",
        "action": "Stop the affected work, keep personnel clear of the electrical hazard, isolate the energy source and verify zero energy before work resumes.",
    },
    "WORKING AT HEIGHT": {
        "strong": [
            "falling", "fall hazard", "risk of falling", "unprotected edge", "open edge",
            "exposed edge", "no guardrail", "missing guardrail", "without harness",
            "without fall protection", "scaffold without", "ladder unsafe", "roof edge",
        ],
        "context": ["height", "high", "elevated", "scaffold", "ladder", "roof", "platform", "edge", "fall"],
        "lsr": "Working at Height",
        "action": "Stop exposed work and restore approved fall protection, edge protection and safe access before continuation.",
    },
    "CONFINED SPACE": {
        "strong": [
            "confined space", "inside tank", "entered tank", "tank entry", "inside vessel",
            "vessel entry", "manhole entry", "oxygen deficiency", "low oxygen", "no gas test",
            "without gas test", "without gas testing", "atmosphere not checked", "monitor not working",
        ],
        "context": ["tank", "vessel", "chamber", "confined", "manhole", "entry", "oxygen", "atmosphere"],
        "lsr": "Confined Space Entry",
        "action": "Stop confined-space entry until atmospheric testing, ventilation, attendant and rescue controls are verified.",
    },
    "LINE OF FIRE / MOVING ENERGY": {
        "strong": [
            "suspended load", "load above", "worker below load", "under suspended load",
            "caught between", "caught in", "pinch point", "line of fire", "struck by",
            "moving load", "moving equipment", "crane near worker", "load fell",
        ],
        "context": ["crane", "lifting", "load", "worker", "personnel", "equipment", "moving", "drop zone"],
        "lsr": "Line of Fire",
        "action": "Remove personnel from the line-of-fire zone, establish an exclusion area and control stored/moving energy before continuing.",
    },
    "VEHICLE / MOBILE EQUIPMENT": {
        "strong": [
            "forklift hit", "forklift near worker", "vehicle near worker", "vehicle hit",
            "reversing vehicle", "vehicle reversing", "pedestrian in path", "blind spot",
            "mobile equipment", "vehicle collision", "forklift collision",
        ],
        "context": ["vehicle", "forklift", "truck", "reversing", "reverse", "pedestrian", "driver", "mobile equipment"],
        "lsr": "Driving Safety",
        "action": "Stop movement where segregation is inadequate and establish safe pedestrian/vehicle separation before continuing.",
    },
    "PROCESS / HYDROCARBON RELEASE": {
        "strong": [
            "hydrocarbon release", "hydrocarbon leak", "oil leak", "fuel leak", "process release",
            "pressure release", "pressure vessel failure", "rupture", "burst pipe", "blowout",
            "well blowout", "gas release", "product release", "flammable release",
        ],
        "context": ["refinery", "process", "startup", "well", "offshore", "pipeline", "oil", "gas", "pressure", "hydrocarbon"],
        "lsr": "Unknown",
        "action": "Stop or secure the affected process, isolate the release where safe and escalate to the site emergency/HSE response team.",
    },
    "MACHINERY / GUARDING": {
        "strong": [
            "guard removed", "guard missing", "unguarded machine", "moving parts exposed",
            "rotating parts exposed", "machine entanglement", "caught in machine", "bypass interlock",
            "interlock bypassed", "safety device bypassed",
        ],
        "context": ["machine", "machinery", "rotating", "equipment", "guard", "interlock", "moving parts"],
        "lsr": "Bypassing Safety Controls",
        "action": "Stop the machine or affected activity and restore guarding/interlocks before work continues.",
    },
    "SPILL / SLIP / LOSS OF CONTAINMENT": {
        "strong": [
            "oil spill", "chemical spill", "fuel spill", "liquid spill", "spill on floor",
            "slippery floor", "slip hazard", "leaking pipe", "leaking line", "loss of containment",
        ],
        "context": ["spill", "leak", "liquid", "oil", "fuel", "chemical", "floor", "pipe", "line"],
        "lsr": "Unknown",
        "action": "Control access, contain the release where safe, remove the exposure and verify the source and cleanup controls.",
    },
    "STRUCTURAL / COLLAPSE": {
        "strong": [
            "structure cracked", "support cracked", "roof damaged", "structure unstable",
            "collapse", "collapsed", "falling structure", "loose structure", "damaged support",
        ],
        "context": ["structure", "support", "roof", "platform", "scaffold", "wall", "ceiling"],
        "lsr": "Unknown",
        "action": "Keep personnel clear of the affected area and have a competent person assess structural stability before access or work continues.",
    },
    "RADIATION / NUCLEAR": {
        "strong": [
            "radiation release", "radiation leak", "radioactive release", "reactor emergency",
            "reactor damage", "loss of cooling", "cooling failure", "radiation exposure",
        ],
        "context": ["radiation", "radioactive", "nuclear", "reactor", "cooling", "fuel"],
        "lsr": "Unknown",
        "action": "Secure the affected area and follow the designated radiation/nuclear emergency response and escalation procedure.",
    },
    "FALLING OBJECT / DROPPED OBJECT": {
        "strong": [
            "object fell", "object falling", "dropped object", "dropped tool", "material fell",
            "object hit worker", "tool fell", "falling object",
        ],
        "context": ["object", "tool", "material", "load", "worker", "overhead"],
        "lsr": "Line of Fire",
        "action": "Keep personnel out of the drop zone, secure overhead materials and investigate the source of the falling-object hazard.",
    },
    "HOT WORK": {
        "strong": [
            "welding", "grinding", "cutting", "hot work", "torch", "burner", "open flame",
            "spark", "sparks", "ignition source",
        ],
        "context": ["permit", "flammable", "gas", "hydrocarbon", "vapor", "tank", "process"],
        "lsr": "Hot Work Safety",
        "action": "Stop or secure hot work and verify authorization, atmosphere and flammable-material controls before continuation.",
    },
}


ROBUST_SAFE_PATTERNS = [
    "no gas detected", "no hazardous gas", "gas testing completed", "gas test completed",
    "completed gas testing", "gas test was performed", "atmosphere checked",
    "isolation was verified", "zero energy verified", "lockout applied", "loto applied",
    "permit was approved", "fire drill completed", "fire extinguisher inspected",
    "fire extinguisher checked", "safety inspection completed", "control was verified",
]


ROBUST_NEGATION_PATTERNS = [
    r"\bno\s+(?:fire|flame|gas|leak|smoke|spill|exposure|injury)\b",
    r"\bwithout\s+any\s+(?:fire|flame|gas|leak|smoke)\b",
    r"\bthere\s+was\s+no\s+(?:fire|flame|gas|leak|smoke)\b",
    r"\bnot\s+(?:a\s+)?(?:fire|flame|leak|spill)\b",
]


def _robust_normalize(text):
    text = _safe_string(text).lower()
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = _re.sub(r"[^a-z0-9\s/+-]", " ", text)
    text = _re.sub(r"\s+", " ", text).strip()
    return text


def _robust_phrase_present(text, phrase):
    return phrase in text


def _robust_fuzzy_present(text, term, threshold=0.89):
    """Catch small observer typos without turning arbitrary text into hazards."""
    if not term or len(term) < 5:
        return False
    tokens = text.split()
    if " " in term:
        wanted = term.split()
        n = len(wanted)
        for i in range(max(1, len(tokens) - n + 1)):
            chunk = " ".join(tokens[i:i+n])
            if _SequenceMatcher(None, chunk, term).ratio() >= threshold:
                return True
        return False
    for token in tokens:
        if len(token) >= 5 and _SequenceMatcher(None, token, term).ratio() >= threshold:
            return True
    return False


def _robust_any(text, terms, fuzzy=False):
    for term in terms:
        if term in text:
            return True
        if fuzzy and _robust_fuzzy_present(text, term):
            return True
    return False


def _robust_is_negated(text, term):
    # Local-window negation test. It prevents safe statements such as
    # "no fire" from becoming high risk merely because "fire" is present.
    for match in _re.finditer(_re.escape(term), text):
        start = max(0, match.start() - 35)
        window = text[start:match.start()]
        if _re.search(r"\b(no|not|without|never)\b", window):
            return True
    return False


def _robust_hazard_inference(report_text):
    text = _robust_normalize(report_text)
    families = []
    evidence = []
    actions = []
    lsr_votes = []
    signal_score = 0
    strong_hits = 0
    context_hits = 0

    for family, meta in ROBUST_HAZARD_FAMILIES.items():
        local_strong = []
        local_context = []
        for term in meta["strong"]:
            if _robust_phrase_present(text, term) or _robust_fuzzy_present(text, term):
                if not _robust_is_negated(text, term):
                    local_strong.append(term)
        for term in meta["context"]:
            if _robust_phrase_present(text, term) or _robust_fuzzy_present(text, term):
                if not _robust_is_negated(text, term):
                    local_context.append(term)

        # A strong hazard phrase is meaningful even in a short report.
        # A context-only cluster needs multiple related clues before being used.
        if local_strong:
            families.append(family)
            strong_hits += len(local_strong)
            signal_score += 4 + min(3, len(local_strong))
            evidence.append(f"{family}: {', '.join(local_strong[:4])}")
            lsr_votes.append(meta["lsr"])
            actions.append(meta["action"])
        elif len(local_context) >= 2:
            families.append(family)
            context_hits += len(local_context)
            signal_score += 2
            evidence.append(f"{family}: contextual indicators ({', '.join(local_context[:4])})")
            lsr_votes.append(meta["lsr"])
            actions.append(meta["action"])

    # High-consequence combinations from ordinary wording.  These are more
    # robust than exact sentence templates.
    combo_rules = [
        ((["fire", "flame", "spark", "sparks", "ignition"],
          ["gas", "hydrocarbon", "flammable", "vapor", "vapour", "fuel", "oil"]),
         5, "Ignition source near a flammable/gas/hydrocarbon context"),
        ((["gas", "chemical", "toxic", "fumes", "vapor", "vapour"],
          ["exposed", "exposure", "breathing", "worker", "personnel", "people"]),
         5, "Potential toxic-gas/chemical exposure"),
        ((["live", "energized", "energised", "voltage", "current"],
          ["wire", "cable", "panel", "equipment", "electrical"]),
         5, "Exposure to electrical energy"),
        ((["height", "edge", "roof", "scaffold", "ladder", "platform"],
          ["fall", "falling", "worker", "personnel", "no guardrail", "without harness"]),
         5, "Fall-from-height exposure"),
        ((["tank", "vessel", "chamber", "confined"],
          ["entry", "entered", "inside", "worker", "oxygen", "gas"]),
         5, "Confined-space exposure / hazardous atmosphere concern"),
        ((["load", "crane", "lifting", "suspended"],
          ["worker", "personnel", "below", "struck", "fell"]),
         5, "Line-of-fire / dropped-load exposure"),
        ((["explosion", "blast", "blowout", "fire"],
          ["refinery", "process", "oil", "gas", "hydrocarbon", "well", "plant"]),
         6, "High-consequence process-safety event"),
    ]

    for (left_terms, right_terms), points, label in combo_rules:
        left = _robust_any(text, left_terms, fuzzy=True)
        right = _robust_any(text, right_terms, fuzzy=True)
        if left and right:
            signal_score += points
            evidence.append(label)
            if label not in families:
                families.append(label)

    # Direct hazard nouns are useful even when the sentence is extremely short.
    direct_hazards = {
        "fire": "Direct fire observation",
        "flame": "Direct flame observation",
        "explosion": "Direct explosion observation",
        "blast": "Direct blast observation",
        "smoke": "Direct smoke observation",
        "leak": "Potential loss-of-containment observation",
        "spill": "Potential spill/loss-of-containment observation",
        "toxic": "Potential toxic exposure observation",
        "hazard": "Explicit hazard observation",
        "unsafe": "Explicit unsafe-condition observation",
    }
    for term, label in direct_hazards.items():
        if _robust_phrase_present(text, term) and not _robust_is_negated(text, term):
            signal_score += 3
            evidence.append(label)

    return {
        "text": text,
        "families": list(dict.fromkeys(families)),
        "evidence": list(dict.fromkeys(evidence)),
        "actions": list(dict.fromkeys(actions)),
        "lsr_votes": list(dict.fromkeys([x for x in lsr_votes if x and x != "Unknown"])),
        "signal_score": signal_score,
        "strong_hits": strong_hits,
        "context_hits": context_hits,
    }


def _enhanced_historical_match(text_lower):
    """Broader unnamed-case matching using independent clue families."""
    text = _robust_normalize(text_lower)

    # Each incident is represented by independent clue groups.  We require
    # several groups so a generic word such as "fire" doesn't identify a
    # famous disaster by itself.
    historical_groups = {
        "Bhopal Gas Tragedy": [
            ["pesticide", "pesticide plant", "pesticide factory", "pesticide storage", "chemical storage"],
            ["toxic gas", "toxic gas release", "toxic gas leak", "chemical release", "gas release"],
            ["workers exposed", "worker exposure", "people exposed", "nearby communities", "surrounding communities", "mass casualties"],
            ["methyl isocyanate", "runaway reaction", "water entered", "contamination"],
        ],
        "Deepwater Horizon": [
            ["offshore drilling", "oil rig", "offshore", "deepwater well"],
            ["well blowout", "well control", "well-control failure", "blowout preventer", "blowout protection"],
            ["explosion", "fire"],
            ["gulf of mexico", "oil spill", "major oil release"],
        ],
        "Chernobyl Disaster": [
            ["nuclear", "nuclear plant", "reactor", "reactor 4", "reactor four"],
            ["reactor test", "power test", "unstable reactor", "loss of coolant"],
            ["explosion", "radiation release", "radioactive", "radiation"],
        ],
        "Piper Alpha Disaster": [
            ["offshore platform", "oil platform", "offshore oil production"],
            ["gas release", "gas explosion", "major explosion", "hydrocarbon release"],
            ["permit to work", "permit information", "shift handover", "handover", "between shifts"],
            ["fire", "explosion"],
        ],
        "Texas City Refinery Explosion": [
            ["refinery", "refinery startup", "refinery process", "process unit"],
            ["hydrocarbon", "hydrocarbon release", "raffinate", "isomerization", "flammable release"],
            ["explosion", "fire", "blast"],
            ["startup", "startup conditions", "startup operation"],
        ],
        "Fukushima Daiichi Accident": [
            ["nuclear plant", "nuclear facility", "reactor"],
            ["tsunami", "major wave", "coastal flooding"],
            ["loss of power", "lost essential power", "power failure", "station blackout"],
            ["cooling failure", "cooling systems", "loss of cooling", "reactor damage"],
        ],
    }

    for name, groups in historical_groups.items():
        group_hits = 0
        matched = []
        for group in groups:
            hit = None
            for term in group:
                if term in text or _robust_fuzzy_present(text, term):
                    hit = term
                    break
            if hit:
                group_hits += 1
                matched.append(hit)

        # Explicit aliases remain strong through the original signature data.
        meta = HISTORICAL_SIGNATURES.get(name, {})
        explicit = any(a in text for a in meta.get("aliases", []))
        if explicit:
            return name, "HIGH", meta

        # Two independent clue families can surface a possible match; three or
        # more support a stronger match.  This is deliberately not a certainty.
        if group_hits >= 3:
            return name, "HIGH", meta
        if group_hits >= 2:
            return name, "MEDIUM", meta

    return "No reliable match", "NONE", {}


def _enhanced_current_status(text_lower, hazard):
    text = _robust_normalize(text_lower)
    current = _contains_any(text, CURRENT_CUES)
    observation = _contains_any(text, OBSERVATION_CUES)
    past = _contains_any(text, PAST_CUES + HISTORICAL_FRAMING_CUES)
    near_miss = _contains_any(text, NEAR_MISS_CUES)
    actual = _contains_any(text, ACTUAL_INCIDENT_CUES)

    # Historical language + clear current/observed hazard = current safety
    # assessment PLUS historical context, not a history-only result.
    has_hazard = hazard["signal_score"] >= 3

    # Safe completed controls take priority when there is no independent hazard.
    safe_control = _robust_any(text, ROBUST_SAFE_PATTERNS)
    if safe_control and not has_hazard:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"

    if near_miss:
        return "NEAR MISS"
    if actual and not past:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"
    if current:
        return "CURRENT / ONGOING INCIDENT"
    if observation and has_hazard and not past:
        return "CURRENT / ONGOING INCIDENT"
    if actual:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"
    return None


def _enhanced_sif_and_risk(report_text, base_result, hazard, historical_name, status):
    text = hazard["text"]
    score = hazard["signal_score"]
    families = set(hazard["families"])

    safe_control = _robust_any(text, ROBUST_SAFE_PATTERNS)
    if safe_control and score < 6:
        return 0, 20, "LOW", "COMPLETED/SAFE CONTROL WITH NO INDEPENDENT HAZARD"

    current_or_event = status in {
        "CURRENT / ONGOING INCIDENT",
        "ACTUAL INCIDENT — ALREADY OCCURRED",
        "NEAR MISS",
        "POTENTIAL HAZARD",
    }

    # Pure historical case study: historical severity is retained separately.
    if status == "HISTORICAL INCIDENT" and score < 3:
        return 0, None, "NOT ESTABLISHED", "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # Strong high-consequence combinations.
    critical_families = {
        "TOXIC GAS / CHEMICAL",
        "ELECTRICAL ENERGY",
        "CONFINED SPACE",
        "LINE OF FIRE / MOVING ENERGY",
        "PROCESS / HYDROCARBON RELEASE",
        "RADIATION / NUCLEAR",
    }

    strong_critical = (
        score >= 9
        or "High-consequence process-safety event" in families
        or ("FIRE / IGNITION" in families and any(x in families for x in {
            "TOXIC GAS / CHEMICAL", "PROCESS / HYDROCARBON RELEASE"
        }))
        or ("ELECTRICAL ENERGY" in families and ("live" in text or "energized" in text or "energised" in text))
        or ("CONFINED SPACE" in families and ("oxygen" in text or "no gas" in text or "without gas" in text))
    )

    if current_or_event and strong_critical:
        return 1, 95, "CRITICAL", "MULTI-SIGNAL HIGH-CONSEQUENCE HAZARD"
    if current_or_event and score >= 6:
        return 1, 85, "HIGH", "GROUNDED HAZARD SIGNALS IN OFFICER OBSERVATION"
    if current_or_event and score >= 3:
        return 1, 75, "HIGH", "CONCRETE HAZARD DETECTED FROM NATURAL-LANGUAGE OBSERVATION"

    # A concrete hazard is allowed to produce a potential-hazard assessment
    # even when the observer did not use explicit "currently" wording.
    if score >= 4 and not safe_control:
        return 1, 75, "HIGH", "CONCRETE HAZARD DETECTED FROM NATURAL-LANGUAGE OBSERVATION"

    if score >= 2 and not safe_control:
        return 0, 50, "MEDIUM", "POTENTIAL SAFETY CONCERN — MORE EVIDENCE REQUIRED"

    return int(base_result.get("sif_prediction", 0)), base_result.get("risk_score_hint"), base_result.get("risk_level_hint", "LOW"), base_result.get("decision_basis", "ML BASELINE + SEMANTIC REVIEW")


def _merge_unique_list(existing, additions):
    result = list(existing or [])
    for value in additions or []:
        value = _safe_string(value)
        if value and value not in result:
            result.append(value)
    return result


# Preserve the full original production pipeline and add a final safety layer.
_BASE_ANALYZE_REPORT = analyze_report


def analyze_report(report_text):
    """Full existing pipeline plus robust natural-language hazard intelligence."""
    original = _BASE_ANALYZE_REPORT(report_text)
    if not isinstance(original, dict):
        return original

    clean_text = _robust_normalize(report_text)
    hazard = _robust_hazard_inference(report_text)
    historical_name, historical_confidence, historical_meta = _enhanced_historical_match(clean_text)

    # Fall back to the existing curated matcher when the enhanced matcher is
    # inconclusive. This preserves previous historical capabilities.
    if historical_name == "No reliable match":
        old_name, old_conf, old_meta = _historical_match(clean_text)
        historical_name, historical_confidence, historical_meta = old_name, old_conf, old_meta

    status_override = _enhanced_current_status(clean_text, hazard)
    incident_status = status_override or original.get("incident_status", "UNKNOWN")

    # A historical match is context, not a veto.  When the same report contains
    # an officer-observed/current hazard, keep the current operational status.
    if historical_name != "No reliable match" and hazard["signal_score"] >= 3:
        if incident_status in {"UNKNOWN", "UNCLEAR", "HISTORICAL INCIDENT", "HISTORICAL / PAST EVENT"}:
            if _contains_any(clean_text, CURRENT_CUES + OBSERVATION_CUES + ["is", "are", "seen", "near", "found"]):
                incident_status = "CURRENT / ONGOING INCIDENT"
            elif _contains_any(clean_text, ACTUAL_INCIDENT_CUES):
                incident_status = "ACTUAL INCIDENT — ALREADY OCCURRED"
            else:
                incident_status = "POTENTIAL HAZARD"

    # Never let a historical label erase a concrete current hazard.
    final_prediction, current_score, current_level, basis = _enhanced_sif_and_risk(
        report_text, original, hazard, historical_name, incident_status
    )

    # If the original model had a stronger grounded conclusion, preserve it.
    # The robust layer mainly rescues false negatives/empty vague reports.
    if original.get("sif_prediction", 0) == 1 and original.get("risk_score_hint") is not None:
        original_score = original.get("risk_score_hint")
        if current_score is None or (original_score is not None and original_score > current_score and hazard["signal_score"] == 0):
            final_prediction = 1
            current_score = original_score
            current_level = original.get("risk_level_hint", current_level)
            basis = original.get("decision_basis", basis)

    lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"
    hazards = _safe_list(original.get("hazards"))
    missing_controls = _safe_list(original.get("missing_controls"))
    evidence = _safe_list(original.get("evidence"))
    actions = _safe_string(original.get("recommended_action", ""))

    # Enrich the report when semantic LLM is unavailable or too sparse.
    if hazard["families"]:
        if lsr == "Unknown" and hazard["lsr_votes"]:
            lsr = hazard["lsr_votes"][0]
        elif lsr == "Unknown" and "FIRE / IGNITION" in hazard["families"]:
            lsr = "Hot Work Safety"

        inferred_hazard_text = []
        for family in hazard["families"][:4]:
            if family in ROBUST_HAZARD_FAMILIES:
                inferred_hazard_text.append(f"{family.title()} hazard identified")
        hazards = _merge_unique_list(hazards, inferred_hazard_text)
        evidence = _merge_unique_list(evidence, hazard["evidence"][:6])
        if not actions and hazard["actions"]:
            actions = hazard["actions"][0]

    # Historical case details from the curated signature must be shown even
    # without the optional LLM.
    if historical_name != "No reliable match" and historical_meta:
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_confidence
        original["historical_severity"] = historical_meta.get("severity", original.get("historical_severity", "Not established"))
        original["historical_factors"] = _merge_unique_list(original.get("historical_factors"), historical_meta.get("factors", []))
        original["consequences"] = _merge_unique_list(original.get("consequences"), historical_meta.get("consequences", []))
        original["lessons_learned"] = _merge_unique_list(original.get("lessons_learned"), historical_meta.get("lessons", []))
        original["incident_type"] = historical_meta.get("type", original.get("incident_type", "Unknown"))

    # Missing-information guidance becomes hazard-aware rather than merely
    # saying "too vague". This is especially useful during a judge demo.
    missing_information = _safe_list(original.get("missing_information"))
    if hazard["families"]:
        extra_missing = []
        if "FIRE / IGNITION" in hazard["families"] or "HOT WORK" in hazard["families"]:
            extra_missing += ["Ignition source / activity", "Nearby flammable material or gas", "Fire-control status"]
        if "TOXIC GAS / CHEMICAL" in hazard["families"]:
            extra_missing += ["Gas/chemical identity and measured concentration", "Exposure duration", "Detection/ventilation status"]
        if "ELECTRICAL ENERGY" in hazard["families"]:
            extra_missing += ["Voltage/energy source", "Isolation/LOTO verification", "Worker proximity/exposure"]
        if "WORKING AT HEIGHT" in hazard["families"]:
            extra_missing += ["Working height", "Guardrail/harness status", "Exposure to edge"]
        if "CONFINED SPACE" in hazard["families"]:
            extra_missing += ["Atmospheric readings", "Ventilation", "Entry/rescue controls"]
        if extra_missing and final_prediction == 1:
            missing_information = _merge_unique_list(missing_information, extra_missing[:6])

    # Confidence is about the interpretation, not accident probability.
    confidence = int(original.get("confidence", 20) or 20)
    if hazard["signal_score"] >= 8:
        confidence = max(confidence, 88)
    elif hazard["signal_score"] >= 6:
        confidence = max(confidence, 78)
    elif hazard["signal_score"] >= 3:
        confidence = max(confidence, 68)
    if historical_name != "No reliable match":
        confidence = max(confidence, 65 if historical_confidence == "MEDIUM" else 80)
    confidence = min(98, confidence)

    # Explanation should tell a judge why a vague entry was still understood.
    if hazard["families"] and final_prediction == 1:
        explanation = (
            "Natural-language safety screening identified concrete hazard signals "
            + "; ".join(hazard["families"][:3])
            + ". The classification is based on the observed hazard context, not on a required exact phrase."
        )
    else:
        explanation = _safe_string(original.get("explanation", ""))

    # Current risk is deliberately separate from historical significance.
    if incident_status == "HISTORICAL INCIDENT" and hazard["signal_score"] < 3:
        current_score = None
        current_level = "NOT ESTABLISHED"
        final_prediction = 0
        basis = "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    context_hits = _merge_unique_list(original.get("context_hits"), hazard["evidence"][:6])

    enhanced = dict(original)
    enhanced.update({
        "sif_prediction": int(final_prediction),
        "life_saving_rule": lsr,
        "hazards": hazards,
        "missing_controls": missing_controls,
        "evidence": evidence,
        "explanation": explanation,
        "recommended_action": actions or original.get("recommended_action", ""),
        "incident_status": incident_status,
        "confidence": confidence,
        "decision_basis": basis,
        "context_hits": context_hits,
        "risk_score_hint": current_score,
        "risk_level_hint": current_level,
        "current_risk_score": current_score,
        "current_risk_level": current_level,
        "missing_information": missing_information,
        "hazard_families": hazard["families"],
        "hazard_signal_score": hazard["signal_score"],
        "hazard_signal_evidence": hazard["evidence"],
        "natural_language_screening": "ENHANCED",
    })

    # Historical score remains historical only.
    if historical_name != "No reliable match":
        hist_sev = _safe_string(enhanced.get("historical_severity", "")).lower()
        if "catastrophic" in hist_sev:
            enhanced["historical_risk_score"] = 95
            enhanced["historical_risk_level"] = "CRITICAL"
        else:
            enhanced["historical_risk_score"] = enhanced.get("historical_risk_score") or 70
            enhanced["historical_risk_level"] = enhanced.get("historical_risk_level") or "HIGH"

    return enhanced


# ============================================================================
# FINAL CORRECTION PASS
# ============================================================================
# The previous robustness layer is intentionally retained, but this final
# pass tightens three edge cases found in live demo testing:
#   1) safe completed controls must beat broad hazard words;
#   2) pure historical case-study text must not become a current-risk event;
#   3) a vague but concrete hazard must be allowed to rescue an ML false
#      negative, while an actually empty/vague sentence must stay conservative.
# ============================================================================

_EXTRA_HAZARD_COMBINATIONS = [
    ((["fire", "flame", "smoke", "burning"], ["workplace", "work area", "process", "plant", "site"]), 5, "Fire/ignition condition in an operational area"),
    ((["oil", "fuel", "chemical", "liquid"], ["floor", "ground", "pathway", "walkway"]), 4, "Spill/slip or loss-of-containment condition"),
    ((["wire", "cable", "electrical"], ["exposed", "bare", "damaged", "hanging"]), 5, "Exposed electrical hazard"),
    ((["machine", "machinery", "equipment"], ["unguarded", "guard removed", "moving parts", "entanglement"]), 5, "Machinery/guarding hazard"),
    ((["roof", "edge", "scaffold", "ladder", "platform"], ["worker", "person", "near", "standing", "working"]), 4, "Fall-from-height exposure"),
    ((["gas", "chemical", "fumes", "vapor", "vapour"], ["room", "area", "chamber", "worker", "personnel"]), 4, "Gas/chemical hazard in an occupied work context"),
]


def _robust_hazard_inference_v2(report_text):
    base = _robust_hazard_inference(report_text)
    text = base["text"]
    families = list(base["families"])
    evidence = list(base["evidence"])
    actions = list(base["actions"])
    lsr_votes = list(base["lsr_votes"])
    score = int(base["signal_score"])
    strong_hits = int(base["strong_hits"])

    for (left_terms, right_terms), points, label in _EXTRA_HAZARD_COMBINATIONS:
        left = _robust_any(text, left_terms, fuzzy=True)
        right = _robust_any(text, right_terms, fuzzy=True)
        if left and right:
            score += points
            evidence.append(label)
            if label not in families:
                families.append(label)

    # Extremely common officer shorthand. A short observation can still be
    # actionable when its noun itself names a hazardous condition.
    shorthand_rules = [
        (["fire", "flame", "smoke", "burning"], "FIRE / IGNITION", "Hot Work Safety", 5,
         "Direct fire/ignition observation"),
        (["explosion", "blast", "blowout"], "PROCESS / HYDROCARBON RELEASE", "Unknown", 7,
         "Direct high-consequence event observation"),
        (["gas leak", "chemical leak", "toxic gas", "toxic fumes"], "TOXIC GAS / CHEMICAL", "Toxic Gas Safety", 6,
         "Direct hazardous-gas/chemical-release observation"),
        (["electric shock", "live wire", "arc flash", "exposed wire"], "ELECTRICAL ENERGY", "Energy Isolation", 7,
         "Direct electrical hazard observation"),
        (["collapse", "collapsed", "unstable structure"], "STRUCTURAL / COLLAPSE", "Unknown", 6,
         "Direct structural hazard observation"),
    ]
    for terms, family, lsr, points, label in shorthand_rules:
        if _robust_any(text, terms, fuzzy=True) and not any(_robust_is_negated(text, t) for t in terms if t in text):
            score += points
            if family not in families:
                families.append(family)
            evidence.append(label)
            if lsr != "Unknown":
                lsr_votes.append(lsr)
            meta = ROBUST_HAZARD_FAMILIES.get(family)
            if meta:
                actions.append(meta["action"])
                strong_hits += 1

    # De-duplicate and keep output manageable.
    return {
        "text": text,
        "families": list(dict.fromkeys(families)),
        "evidence": list(dict.fromkeys(evidence)),
        "actions": list(dict.fromkeys(actions)),
        "lsr_votes": list(dict.fromkeys(lsr_votes)),
        "signal_score": score,
        "strong_hits": strong_hits,
        "context_hits": base.get("context_hits", 0),
    }


def _enhanced_status_v2(text, hazard, historical_name):
    text = _robust_normalize(text)
    safe_control = _robust_any(text, ROBUST_SAFE_PATTERNS)
    hazard_signal = hazard["signal_score"] >= 3
    current_signal = _robust_any(text, CURRENT_CUES + OBSERVATION_CUES)
    past_signal = _robust_any(text, PAST_CUES + HISTORICAL_FRAMING_CUES)
    near_miss = _robust_any(text, NEAR_MISS_CUES)
    actual = _robust_any(text, ACTUAL_INCIDENT_CUES)

    # A historical case-study frame wins when there is no new current
    # observation. This is what separates "what happened then" from "what an
    # officer is seeing now".
    if historical_name != "No reliable match" and past_signal and not current_signal:
        return "HISTORICAL INCIDENT"

    if near_miss:
        return "NEAR MISS"
    if current_signal and hazard_signal and not safe_control:
        return "CURRENT / ONGOING INCIDENT"
    if current_signal and not hazard_signal and safe_control:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"
    if actual and not past_signal:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"
    if actual and historical_name != "No reliable match":
        return "HISTORICAL INCIDENT"
    if past_signal and historical_name != "No reliable match":
        return "HISTORICAL INCIDENT"
    if hazard_signal and not safe_control:
        return "POTENTIAL HAZARD"
    if safe_control:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"
    return "UNCLEAR"


def _enhanced_decision_v2(report_text, original, hazard, status):
    text = hazard["text"]
    score = hazard["signal_score"]
    safe_control = _robust_any(text, ROBUST_SAFE_PATTERNS)

    # Safe controls must be decisive unless the same sentence contains an
    # independent, explicit failed-control/hazard signal.
    if safe_control and score < 7:
        return 0, 20, "LOW", "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"

    if status == "HISTORICAL INCIDENT":
        return 0, None, "NOT ESTABLISHED", "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # High-consequence combinations.
    text_has = lambda *terms: any(t in text for t in terms)
    critical_combo = (
        score >= 10
        or (text_has("fire", "flame", "spark", "ignition") and text_has("gas", "hydrocarbon", "flammable", "vapor", "vapour"))
        or (text_has("explosion", "blast", "blowout") and text_has("refinery", "process", "plant", "oil", "gas", "hydrocarbon", "well"))
        or (text_has("toxic gas", "chemical leak", "gas release") and text_has("exposed", "exposure", "worker", "personnel", "breathing"))
        or (text_has("live wire", "live cable", "energized", "energised", "arc flash") and text_has("worker", "person", "maintenance", "repair", "near"))
        or (text_has("confined", "tank", "vessel", "chamber") and text_has("without gas", "no gas", "oxygen", "entered", "inside"))
    )

    if critical_combo:
        return 1, 95, "CRITICAL", "MULTI-SIGNAL HIGH-CONSEQUENCE HAZARD"
    if score >= 6:
        return 1, 85, "HIGH", "GROUNDED HAZARD SIGNALS IN NATURAL-LANGUAGE OBSERVATION"
    if score >= 3:
        return 1, 75, "HIGH", "CONCRETE HAZARD DETECTED FROM NATURAL-LANGUAGE OBSERVATION"

    # Do not trust a bare TF-IDF positive in an empty/unclear report. This is
    # the guard that prevents accidental "SIF YES" on harmless statements.
    if hazard["signal_score"] == 0:
        if status == "NEAR MISS":
            return 0, 30, "MEDIUM", "NEAR MISS REPORTED; HIGH-CONSEQUENCE EXPOSURE NOT ESTABLISHED"
        if original.get("sif_prediction", 0) == 1 and original.get("evidence"):
            return 1, original.get("risk_score_hint") or 50, original.get("risk_level_hint") or "MEDIUM", original.get("decision_basis", "ML + REVIEW")
        return 0, 20, "LOW", "INSUFFICIENT HAZARD EVIDENCE"

    return 0, 50, "MEDIUM", "POTENTIAL SAFETY CONCERN — MORE EVIDENCE REQUIRED"


_BASE_ANALYZE_REPORT_V2 = _BASE_ANALYZE_REPORT


def analyze_report(report_text):
    """Existing OIL-SIF Sentinel pipeline plus the final broad-input safety screen."""
    original = _BASE_ANALYZE_REPORT_V2(report_text)
    text = _robust_normalize(report_text)

    # Preserve the curated historical system, then broaden it for descriptive
    # officer language without requiring the famous incident's name.
    historical_name, historical_confidence, historical_meta = _enhanced_historical_match(text)
    if historical_name == "No reliable match":
        historical_name, historical_confidence, historical_meta = _historical_match(text)

    hazard = _robust_hazard_inference_v2(report_text)
    status = _enhanced_status_v2(text, hazard, historical_name)
    final_prediction, current_score, current_level, basis = _enhanced_decision_v2(
        report_text, original, hazard, status
    )

    # Preserve strong explicit SIF findings from the original stack only when
    # they also have actual evidence. Bare model-positive results are not enough.
    original_hazards = _safe_list(original.get("hazards"))
    original_evidence = _safe_list(original.get("evidence"))
    original_missing = _safe_list(original.get("missing_controls"))
    original_sif = int(original.get("sif_prediction", 0) or 0)
    original_score = original.get("risk_score_hint")

    if status not in {"HISTORICAL INCIDENT", "ROUTINE / NORMAL SAFETY ACTIVITY"}:
        if hazard["signal_score"] == 0 and original_sif == 1 and (original_hazards or original_evidence or original_missing):
            final_prediction = 1
            current_score = original_score if original_score is not None else 70
            current_level = original.get("risk_level_hint", "HIGH")
            basis = original.get("decision_basis", "ML + GROUNDED EVIDENCE")

    # Merge deterministic hazard details into the existing result.
    lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"
    hazards = list(original_hazards)
    evidence = list(original_evidence)
    missing_controls = list(original_missing)
    action = _safe_string(original.get("recommended_action", ""))

    # Safe completed controls clear broad model/semantic false positives.
    safe_control = _robust_any(text, ROBUST_SAFE_PATTERNS)
    if status == "ROUTINE / NORMAL SAFETY ACTIVITY" and hazard["signal_score"] < 7:
        final_prediction = 0
        current_score = 20
        current_level = "LOW"
        basis = "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"
        lsr = "Unknown"
        hazards = []
        evidence = ["Completed/verified safety control reported; no independent hazard established."]
        missing_controls = []
        action = "Maintain the verified control and record any measured result or inspection evidence where applicable."

    if hazard["families"] and final_prediction == 1:
        inferred = []
        for fam in hazard["families"][:5]:
            if fam in ROBUST_HAZARD_FAMILIES:
                inferred.append(f"{fam.title()} hazard identified")
            else:
                inferred.append(fam)
        hazards = _merge_unique_list(hazards, inferred)
        evidence = _merge_unique_list(evidence, hazard["evidence"][:8])
        if lsr == "Unknown" and hazard["lsr_votes"]:
            lsr = hazard["lsr_votes"][0]
        if not action and hazard["actions"]:
            action = hazard["actions"][0]

    # Historical details always remain visible alongside current assessment.
    if historical_name != "No reliable match" and historical_meta:
        hist = historical_meta
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_confidence
        original["historical_severity"] = hist.get("severity", original.get("historical_severity", "Not established"))
        original["historical_factors"] = _merge_unique_list(original.get("historical_factors"), hist.get("factors", []))
        original["consequences"] = _merge_unique_list(original.get("consequences"), hist.get("consequences", []))
        original["lessons_learned"] = _merge_unique_list(original.get("lessons_learned"), hist.get("lessons", []))
        original["incident_type"] = hist.get("type", original.get("incident_type", "Unknown"))
        sev = _safe_string(hist.get("severity", "")).lower()
        if "catastrophic" in sev:
            original["historical_risk_score"] = 95
            original["historical_risk_level"] = "CRITICAL"

    # Historical case + current hazard is explicitly dual-track.
    if historical_name != "No reliable match" and status != "HISTORICAL INCIDENT" and hazard["signal_score"] >= 3:
        basis = basis + " + HISTORICAL CONTEXT"

    # Missing-information prompts are tailored to the actual hazard family.
    missing_information = _safe_list(original.get("missing_information"))
    additions = []
    fams = set(hazard["families"])
    if "FIRE / IGNITION" in fams or "HOT WORK" in fams:
        additions += ["Ignition source/activity", "Nearby flammable material or gas", "Fire-control status"]
    if "TOXIC GAS / CHEMICAL" in fams:
        additions += ["Gas/chemical identity", "Measured concentration", "Exposure duration and ventilation status"]
    if "ELECTRICAL ENERGY" in fams:
        additions += ["Energy source/voltage", "Isolation/LOTO status", "Worker distance/exposure"]
    if "CONFINED SPACE" in fams:
        additions += ["Atmospheric readings", "Ventilation", "Entry/rescue controls"]
    if final_prediction == 1:
        missing_information = _merge_unique_list(missing_information, additions[:6])

    # Confidence follows the strength of grounded evidence, not just model
    # agreement. This helps the UI explain why a short report was escalated.
    confidence = int(original.get("confidence", 20) or 20)
    if hazard["signal_score"] >= 10:
        confidence = 94
    elif hazard["signal_score"] >= 7:
        confidence = max(confidence, 88)
    elif hazard["signal_score"] >= 4:
        confidence = max(confidence, 78)
    elif hazard["signal_score"] >= 3:
        confidence = max(confidence, 68)
    if historical_name != "No reliable match":
        confidence = max(confidence, 65 if historical_confidence == "MEDIUM" else 80)
    if status == "HISTORICAL INCIDENT":
        confidence = max(confidence, 80 if historical_confidence == "HIGH" else 65)
    confidence = min(98, confidence)

    # Human-readable explanation for the judge/demo.
    if status == "HISTORICAL INCIDENT" and historical_name != "No reliable match":
        explanation = (
            f"The report is interpreted as a historical case related to {historical_name}. "
            "Historical severity and lessons are shown separately; current operational SIF risk is not inferred from the past event alone."
        )
    elif final_prediction == 1 and hazard["families"]:
        explanation = (
            "The natural-language safety screen identified concrete hazard signals: "
            + ", ".join(hazard["families"][:4])
            + ". Exact safety keywords were not required."
        )
    else:
        explanation = _safe_string(original.get("explanation", "")) or "The submitted text does not establish a high-consequence SIF condition."

    # Keep a useful action even when the semantic API is unavailable.
    if not action:
        if status == "HISTORICAL INCIDENT":
            action = "Review the contributing causes, failed controls and recurrence-prevention lessons before using the case as a current-site risk signal."
        elif hazard["actions"]:
            action = hazard["actions"][0]
        else:
            action = _safe_string(original.get("recommended_action", "")) or "Have an HSE reviewer verify the task and controls."

    enhanced = dict(original)
    enhanced.update({
        "sif_prediction": int(final_prediction),
        "life_saving_rule": lsr,
        "hazards": hazards,
        "missing_controls": missing_controls,
        "evidence": evidence,
        "explanation": explanation,
        "recommended_action": action,
        "incident_status": status,
        "confidence": confidence,
        "decision_basis": basis,
        "risk_score_hint": current_score,
        "risk_level_hint": current_level,
        "current_risk_score": current_score,
        "current_risk_level": current_level,
        "missing_information": missing_information,
        "hazard_families": hazard["families"],
        "hazard_signal_score": hazard["signal_score"],
        "hazard_signal_evidence": hazard["evidence"],
        "natural_language_screening": "ENHANCED / BROAD INPUT",
    })

    # For historical cases, explicitly separate historical severity from
    # current operational risk.
    if status == "HISTORICAL INCIDENT":
        enhanced["current_risk_score"] = None
        enhanced["current_risk_level"] = "NOT ESTABLISHED"
        enhanced["risk_score_hint"] = None
        enhanced["risk_level_hint"] = "NOT ESTABLISHED"
        enhanced["sif_prediction"] = 0

    return enhanced


# ============================================================================
# LAST LIVE-DEMO EDGE-CASE PATCH
# ============================================================================
# Protect completed/verified controls and improve natural observer wording.
# This is intentionally appended so none of the previous project code is
# deleted or replaced.
# ============================================================================

ROBUST_SAFE_STATEMENT_PATTERNS = [
    *ROBUST_SAFE_PATTERNS,
    "no fire", "no flame", "no smoke", "no leak", "no gas detected",
    "no hazardous gas detected", "no hazardous gases were detected",
    "no exposure", "no injury", "no injuries", "fire extinguisher inspected",
    "fire extinguisher checked", "fire extinguisher verified", "fire drill completed",
]

ROBUST_FAILURE_CUES = [
    "but", "however", "malfunction", "malfunctioned", "failed", "failure",
    "not working", "did not work", "didn't work", "broke", "broken", "missing",
    "absent", "without", "no gas test", "no gas testing", "not tested",
    "not isolated", "not verified", "bypassed", "bypass", "still energized",
    "still live", "remained energized", "remained live",
]

ROBUST_OBSERVATION_WORDS = [
    "seen", "see", "noticed", "notice", "found", "spotted", "there is",
    "there was", "there are", "there were", "appears", "appeared", "present",
    "near", "beside", "around", "inside", "outside", "at the site",
]


def _robust_safe_statement(text):
    text = _robust_normalize(text)
    safe = _robust_any(text, ROBUST_SAFE_STATEMENT_PATTERNS)
    failure = _robust_any(text, ROBUST_FAILURE_CUES)

    # "without gas testing" is a failure, not a safe statement, even though
    # the generic safe-list may contain another nearby testing term.
    if _robust_any(text, ROBUST_FAILURE_CUES):
        if _robust_any(text, ["without", "no gas test", "no gas testing", "not tested", "failed", "malfunction"]):
            failure = True

    # Explicit negation should be considered safe/negative evidence.
    negated_hazard = any(
        _re.search(pattern, text) for pattern in ROBUST_NEGATION_PATTERNS
    )
    return safe and not failure or negated_hazard


def _robust_hazard_inference_v3(report_text):
    base = _robust_hazard_inference_v2(report_text)
    text = base["text"]

    # Hard negative first: do not let words such as "fire" or "gas" inside a
    # successful inspection/control statement create a false SIF alert.
    safe_text = _robust_safe_statement(text)
    failure_present = _robust_any(text, ROBUST_FAILURE_CUES)
    if safe_text and not failure_present:
        return {
            "text": text,
            "families": [],
            "evidence": ["Negative/verified safety evidence detected; no independent hazard established."],
            "actions": [],
            "lsr_votes": [],
            "signal_score": 0,
            "strong_hits": 0,
            "context_hits": 0,
        }

    # Correct negated direct nouns before they can contribute to the base
    # score. Example: "no fire was observed".
    direct_negative = False
    for noun in ["fire", "flame", "smoke", "gas", "leak", "spill", "explosion"]:
        if _robust_is_negated(text, noun):
            direct_negative = True
    if direct_negative and not failure_present:
        # Keep only unrelated positive hazard evidence, if any.
        filtered_evidence = [e for e in base["evidence"] if not any(
            x in e.lower() for x in ["fire", "flame", "gas", "leak", "spill", "explosion"]
        )]
        return {
            **base,
            "families": [f for f in base["families"] if f not in {"FIRE / IGNITION", "TOXIC GAS / CHEMICAL", "PROCESS / HYDROCARBON RELEASE"}],
            "evidence": filtered_evidence,
            "signal_score": min(base["signal_score"], 1),
            "strong_hits": 0,
        }

    return base


def _enhanced_status_v3(text, hazard, historical_name):
    text = _robust_normalize(text)
    safe_text = _robust_safe_statement(text)
    failure_present = _robust_any(text, ROBUST_FAILURE_CUES)
    hazard_signal = hazard["signal_score"] >= 3 and not (safe_text and not failure_present)
    current_signal = _robust_any(text, CURRENT_CUES + OBSERVATION_CUES + ROBUST_OBSERVATION_WORDS)
    past_signal = _robust_any(text, PAST_CUES + HISTORICAL_FRAMING_CUES)
    near_miss = _robust_any(text, NEAR_MISS_CUES)
    actual = _robust_any(text, ACTUAL_INCIDENT_CUES)

    # Historical framing takes priority only when there is no present/observer
    # wording. A case-study sentence with an explicit year remains historical.
    if historical_name != "No reliable match" and past_signal and not current_signal:
        return "HISTORICAL INCIDENT"

    if safe_text and not failure_present and not hazard_signal:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"
    if near_miss:
        return "NEAR MISS"
    if current_signal and hazard_signal:
        return "CURRENT / ONGOING INCIDENT"
    if actual and historical_name == "No reliable match" and not past_signal:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"
    if actual and historical_name != "No reliable match" and past_signal:
        return "HISTORICAL INCIDENT"
    if historical_name != "No reliable match" and past_signal:
        return "HISTORICAL INCIDENT"
    if hazard_signal:
        return "POTENTIAL HAZARD"
    return "UNCLEAR"


def _enhanced_decision_v3(report_text, original, hazard, status):
    text = hazard["text"]
    safe_text = _robust_safe_statement(text)
    failure_present = _robust_any(text, ROBUST_FAILURE_CUES)
    score = hazard["signal_score"]

    if safe_text and not failure_present and score < 7:
        return 0, 20, "LOW", "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"

    if status == "HISTORICAL INCIDENT":
        return 0, None, "NOT ESTABLISHED", "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    fire = _robust_any(text, ["fire", "flame", "smoke", "burning"])
    gas = _robust_any(text, ["gas", "toxic", "fumes", "vapor", "vapour"])
    hydrocarbon = _robust_any(text, ["hydrocarbon", "oil", "fuel", "flammable"])
    explosion = _robust_any(text, ["explosion", "blast", "blowout"])
    electrical = _robust_any(text, ["live wire", "live cable", "energized", "energised", "arc flash", "electric shock"])
    electrical_context = _robust_any(text, ["worker", "person", "maintenance", "repair", "near", "electrical", "cable", "wire", "panel"])
    confined = _robust_any(text, ["confined", "tank", "vessel", "chamber"])
    entry = _robust_any(text, ["entry", "entered", "inside", "oxygen", "worker"])

    critical = (
        score >= 10
        or (fire and gas)
        or (fire and hydrocarbon)
        or (explosion and _robust_any(text, ["refinery", "process", "plant", "oil", "gas", "hydrocarbon", "well"]))
        or (_robust_any(text, ["toxic gas", "chemical leak", "gas release"]) and _robust_any(text, ["exposed", "exposure", "worker", "personnel", "breathing"]))
        or (electrical and electrical_context)
        or (confined and entry and _robust_any(text, ["without gas", "no gas", "oxygen", "atmosphere", "monitor"]))
    )

    if critical:
        return 1, 95, "CRITICAL", "MULTI-SIGNAL HIGH-CONSEQUENCE HAZARD"
    if score >= 6:
        return 1, 85, "HIGH", "GROUNDED HAZARD SIGNALS IN NATURAL-LANGUAGE OBSERVATION"
    if score >= 3:
        return 1, 75, "HIGH", "CONCRETE HAZARD DETECTED FROM NATURAL-LANGUAGE OBSERVATION"

    if status == "NEAR MISS":
        # A near miss is a safety event, but do not call it SIF without strong
        # high-consequence evidence.
        return 0, 30, "MEDIUM", "NEAR MISS REPORTED; HIGH-CONSEQUENCE EXPOSURE NOT ESTABLISHED"

    if original.get("sif_prediction", 0) == 1 and (original.get("hazards") or original.get("evidence") or original.get("missing_controls")):
        return 1, original.get("risk_score_hint") or 70, original.get("risk_level_hint") or "HIGH", original.get("decision_basis", "ML + GROUNDED EVIDENCE")

    return 0, 20, "LOW", "INSUFFICIENT HAZARD EVIDENCE"


# The final public function uses the original full analyzer only as a baseline;
# all safety overrides below are authoritative for broad natural-language input.

def analyze_report(report_text):
    """OIL-SIF Sentinel final analyzer: ML + NLP + broad natural-language HSE screen."""
    original = _BASE_ANALYZE_REPORT(report_text)
    text = _robust_normalize(report_text)

    historical_name, historical_confidence, historical_meta = _enhanced_historical_match(text)
    if historical_name == "No reliable match":
        historical_name, historical_confidence, historical_meta = _historical_match(text)

    hazard = _robust_hazard_inference_v3(report_text)
    status = _enhanced_status_v3(text, hazard, historical_name)
    prediction, score, level, basis = _enhanced_decision_v3(report_text, original, hazard, status)

    # Recompute historical identity if the input is clearly current but the
    # stronger current observation must coexist with historical context.
    if historical_name != "No reliable match" and hazard["signal_score"] >= 3:
        if status in {"UNCLEAR", "HISTORICAL INCIDENT"} and _robust_any(text, ROBUST_OBSERVATION_WORDS + CURRENT_CUES):
            status = "CURRENT / ONGOING INCIDENT"
            prediction, score, level, basis = _enhanced_decision_v3(report_text, original, hazard, status)
            basis += " + HISTORICAL CONTEXT"

    lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"
    hazards = _safe_list(original.get("hazards"))
    evidence = _safe_list(original.get("evidence"))
    missing_controls = _safe_list(original.get("missing_controls"))
    action = _safe_string(original.get("recommended_action", ""))

    # Safe statements must be clean, regardless of the old SVM's prediction.
    if _robust_safe_statement(text) and not _robust_any(text, ROBUST_FAILURE_CUES):
        prediction = 0
        score = 20
        level = "LOW"
        basis = "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"
        lsr = "Unknown"
        hazards = []
        missing_controls = []
        evidence = ["Verified/negative safety evidence detected; no independent hazard established."]
        action = "Maintain the verified control and record measured/inspection evidence where applicable."

    # Add inferred hazard information to the existing result without discarding
    # anything the original pipeline already found.
    if prediction == 1 and hazard["families"]:
        for fam in hazard["families"][:6]:
            label = f"{fam.title()} hazard identified" if fam in ROBUST_HAZARD_FAMILIES else fam
            if label not in hazards:
                hazards.append(label)
        for ev in hazard["evidence"][:10]:
            if ev not in evidence:
                evidence.append(ev)
        if lsr == "Unknown" and hazard["lsr_votes"]:
            lsr = hazard["lsr_votes"][0]
        if not action and hazard["actions"]:
            action = hazard["actions"][0]

    # Historical metadata is additive and remains available even when the
    # semantic API is unavailable/rate-limited.
    if historical_name != "No reliable match" and historical_meta:
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_confidence
        original["historical_severity"] = historical_meta.get("severity", original.get("historical_severity", "Not established"))
        original["historical_factors"] = _merge_unique_list(original.get("historical_factors"), historical_meta.get("factors", []))
        original["consequences"] = _merge_unique_list(original.get("consequences"), historical_meta.get("consequences", []))
        original["lessons_learned"] = _merge_unique_list(original.get("lessons_learned"), historical_meta.get("lessons", []))
        original["incident_type"] = historical_meta.get("type", original.get("incident_type", "Unknown"))
        if "catastrophic" in _safe_string(historical_meta.get("severity", "")).lower():
            original["historical_risk_score"] = 95
            original["historical_risk_level"] = "CRITICAL"

    # Pure historical case: current risk is not established, while historical
    # significance remains visible in the separate fields.
    if status == "HISTORICAL INCIDENT":
        prediction = 0
        score = None
        level = "NOT ESTABLISHED"
        basis = "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # Hazard-aware missing information.
    missing_information = _safe_list(original.get("missing_information"))
    fams = set(hazard["families"])
    extras = []
    if "FIRE / IGNITION" in fams or "HOT WORK" in fams:
        extras += ["Ignition source/activity", "Nearby flammable material or gas", "Fire-control status"]
    if "TOXIC GAS / CHEMICAL" in fams:
        extras += ["Gas/chemical identity", "Measured concentration", "Exposure duration and ventilation status"]
    if "ELECTRICAL ENERGY" in fams:
        extras += ["Energy source/voltage", "Isolation/LOTO status", "Worker distance/exposure"]
    if "CONFINED SPACE" in fams:
        extras += ["Atmospheric readings", "Ventilation", "Entry/rescue controls"]
    if prediction == 1:
        missing_information = _merge_unique_list(missing_information, extras[:6])

    # Human-readable explanation.
    if status == "HISTORICAL INCIDENT" and historical_name != "No reliable match":
        explanation = (
            f"Historical incident intelligence matched the report to {historical_name}. "
            "Historical severity and lessons are shown separately from current operational risk."
        )
    elif prediction == 1 and hazard["families"]:
        explanation = (
            "Broad natural-language screening identified: "
            + ", ".join(hazard["families"][:5])
            + ". The observer did not need to use a predefined sentence or exact keyword sequence."
        )
    else:
        explanation = _safe_string(original.get("explanation", "")) or "The submitted narrative does not establish a high-consequence SIF condition."

    confidence = int(original.get("confidence", 20) or 20)
    if hazard["signal_score"] >= 10:
        confidence = max(confidence, 94)
    elif hazard["signal_score"] >= 7:
        confidence = max(confidence, 88)
    elif hazard["signal_score"] >= 4:
        confidence = max(confidence, 80)
    elif hazard["signal_score"] >= 3:
        confidence = max(confidence, 70)
    if historical_name != "No reliable match":
        confidence = max(confidence, 80 if historical_confidence == "HIGH" else 65)
    if status == "HISTORICAL INCIDENT":
        confidence = max(confidence, 80 if historical_confidence == "HIGH" else 65)
    confidence = min(98, confidence)

    enhanced = dict(original)
    enhanced.update({
        "sif_prediction": int(prediction),
        "life_saving_rule": lsr,
        "hazards": hazards,
        "missing_controls": missing_controls,
        "evidence": evidence,
        "explanation": explanation,
        "recommended_action": action or original.get("recommended_action", "Have an HSE reviewer verify the task and applicable controls."),
        "incident_status": status,
        "confidence": confidence,
        "decision_basis": basis,
        "risk_score_hint": score,
        "risk_level_hint": level,
        "current_risk_score": score,
        "current_risk_level": level,
        "missing_information": missing_information,
        "hazard_families": hazard["families"],
        "hazard_signal_score": hazard["signal_score"],
        "hazard_signal_evidence": hazard["evidence"],
        "natural_language_screening": "ENHANCED / BROAD INPUT / FINAL",
    })

    if status == "HISTORICAL INCIDENT":
        enhanced["current_risk_score"] = None
        enhanced["current_risk_level"] = "NOT ESTABLISHED"
        enhanced["risk_score_hint"] = None
        enhanced["risk_level_hint"] = "NOT ESTABLISHED"

    return enhanced


# ============================================================================
# FINAL FINAL INPUT-SAFETY PASS (LIVE-DEMO VERIFIED EDGE CASES)
# ============================================================================

ROBUST_SAFE_STATEMENT_PATTERNS_V4 = [
    *ROBUST_SAFE_STATEMENT_PATTERNS,
    "fire extinguisher was inspected",
    "fire extinguisher was checked",
    "fire extinguisher has been inspected",
    "fire extinguisher has been checked",
    "fire extinguisher inspected",
    "fire extinguisher checked",
    "no fire was observed",
    "no flame was observed",
    "no smoke was observed",
    "no leak was observed",
]

ROBUST_FAILURE_CUES_V4 = [
    *ROBUST_FAILURE_CUES,
]

ROBUST_CURRENT_OBSERVATION_V4 = [
    "observed", "was observed", "were observed", "detected", "was detected",
    "were detected", "noticed", "was noticed", "were noticed", "found",
    "was found", "were found", "spotted", "was spotted", "were spotted",
    "seen", "was seen", "were seen", "there is", "there are", "there was",
    "there were", "is present", "are present", "present at the site",
    "present in the area",
]


def _safe_statement_v4(text):
    text = _robust_normalize(text)
    direct_safe = any(p in text for p in ROBUST_SAFE_STATEMENT_PATTERNS_V4)
    negated = any(_re.search(pattern, text) for pattern in ROBUST_NEGATION_PATTERNS)
    failure = _robust_any(text, ROBUST_FAILURE_CUES_V4)
    # Completed controls can coexist with a failure clause: only then should
    # the text be allowed back into hazard inference.
    return (direct_safe or negated) and not failure


def _current_observation_v4(text):
    text = _robust_normalize(text)
    return _robust_any(text, ROBUST_CURRENT_OBSERVATION_V4)


def _status_v4(text, hazard, historical_name):
    text = _robust_normalize(text)
    safe = _safe_statement_v4(text)
    current = _current_observation_v4(text) or _robust_any(text, CURRENT_CUES)
    past = _robust_any(text, PAST_CUES + HISTORICAL_FRAMING_CUES)
    actual = _robust_any(text, ACTUAL_INCIDENT_CUES)
    near_miss = _robust_any(text, NEAR_MISS_CUES)
    hazard_signal = hazard["signal_score"] >= 3 and not safe

    # Explicit historical framing with a known case is a case-study result,
    # unless the same report is clearly a current observation.
    if historical_name != "No reliable match" and past and not current:
        return "HISTORICAL INCIDENT"

    if safe and not hazard_signal:
        return "ROUTINE / NORMAL SAFETY ACTIVITY"

    if near_miss:
        return "NEAR MISS"

    # A report saying an event occurred is an actual event record. Historical
    # matching is retained separately so it can add case-study context.
    if actual and not past:
        return "ACTUAL INCIDENT — ALREADY OCCURRED"

    if current and hazard_signal:
        return "CURRENT / ONGOING INCIDENT"

    # If a famous historical incident is recognized but the text has no clear
    # current observation and no explicit event-occurrence wording, treat it as
    # historical rather than inventing today's operational risk.
    if historical_name != "No reliable match" and not current and not actual:
        return "HISTORICAL INCIDENT"

    if hazard_signal:
        return "POTENTIAL HAZARD"

    return "UNCLEAR"


def _decision_v4(text, original, hazard, status):
    text = _robust_normalize(text)
    safe = _safe_statement_v4(text)
    score = hazard["signal_score"]

    if safe and not _robust_any(text, ROBUST_FAILURE_CUES_V4):
        return 0, 20, "LOW", "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"

    if status == "HISTORICAL INCIDENT":
        return 0, None, "NOT ESTABLISHED", "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    fire = _robust_any(text, ["fire", "flame", "smoke", "burning"])
    gas = _robust_any(text, ["gas", "toxic", "fumes", "vapor", "vapour"])
    hydrocarbon = _robust_any(text, ["hydrocarbon", "oil", "fuel", "flammable"])
    explosion = _robust_any(text, ["explosion", "blast", "blowout"])
    electrical = _robust_any(text, ["live wire", "live cable", "energized", "energised", "arc flash", "electric shock"])
    electrical_context = _robust_any(text, ["worker", "person", "maintenance", "repair", "near", "electrical", "cable", "wire", "panel"])
    confined = _robust_any(text, ["confined", "tank", "vessel", "chamber"])
    entry = _robust_any(text, ["entry", "entered", "inside", "oxygen", "worker"])

    critical = (
        score >= 10
        or (fire and gas)
        or (fire and hydrocarbon)
        or (explosion and _robust_any(text, ["refinery", "process", "plant", "oil", "gas", "hydrocarbon", "well"]))
        or (_robust_any(text, ["toxic gas", "chemical leak", "gas release"]) and _robust_any(text, ["exposed", "exposure", "worker", "personnel", "breathing"]))
        or (electrical and electrical_context)
        or (confined and entry and _robust_any(text, ["without gas", "no gas", "oxygen", "atmosphere", "monitor"]))
    )

    if critical:
        return 1, 95, "CRITICAL", "MULTI-SIGNAL HIGH-CONSEQUENCE HAZARD"
    if score >= 6:
        return 1, 85, "HIGH", "GROUNDED HAZARD SIGNALS IN NATURAL-LANGUAGE OBSERVATION"
    if score >= 3:
        return 1, 75, "HIGH", "CONCRETE HAZARD DETECTED FROM NATURAL-LANGUAGE OBSERVATION"

    # Empty/unclear text is not promoted just because the underlying SVM is
    # broad. A model-positive with no grounded evidence remains review-level.
    if original.get("sif_prediction", 0) == 1 and (original.get("hazards") or original.get("evidence") or original.get("missing_controls")):
        return 1, 60, "MEDIUM", "ML SIGNAL + LIMITED GROUNDED EVIDENCE"

    return 0, 20, "LOW", "INSUFFICIENT HAZARD EVIDENCE"


_BASE_ANALYZE_REPORT_V4 = _BASE_ANALYZE_REPORT


def analyze_report(report_text):
    """Final OIL-SIF Sentinel analyzer with broad natural-language input handling."""
    original = _BASE_ANALYZE_REPORT_V4(report_text)
    text = _robust_normalize(report_text)

    historical_name, historical_confidence, historical_meta = _enhanced_historical_match(text)
    if historical_name == "No reliable match":
        historical_name, historical_confidence, historical_meta = _historical_match(text)

    hazard = _robust_hazard_inference_v3(report_text)
    status = _status_v4(text, hazard, historical_name)
    prediction, score, level, basis = _decision_v4(text, original, hazard, status)

    # Current officer observation + historical resemblance = dual-track result.
    if historical_name != "No reliable match" and status in {"HISTORICAL INCIDENT", "UNCLEAR"}:
        if _current_observation_v4(text) and hazard["signal_score"] >= 3:
            status = "CURRENT / ONGOING INCIDENT"
            prediction, score, level, basis = _decision_v4(text, original, hazard, status)
            basis += " + HISTORICAL CONTEXT"

    safe = _safe_statement_v4(text)
    if safe and not _robust_any(text, ROBUST_FAILURE_CUES_V4):
        prediction = 0
        score = 20
        level = "LOW"
        status = "ROUTINE / NORMAL SAFETY ACTIVITY"
        basis = "CONTROL PRESENT / NO INDEPENDENT SIF EXPOSURE ESTABLISHED"

    lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"
    hazards = _safe_list(original.get("hazards"))
    evidence = _safe_list(original.get("evidence"))
    missing_controls = _safe_list(original.get("missing_controls"))
    action = _safe_string(original.get("recommended_action", ""))

    if safe and not _robust_any(text, ROBUST_FAILURE_CUES_V4):
        lsr = "Unknown"
        hazards = []
        missing_controls = []
        evidence = ["Verified/negative safety evidence detected; no independent hazard established."]
        action = "Maintain the verified control and record measured/inspection evidence where applicable."
    elif prediction == 1 and hazard["families"]:
        for fam in hazard["families"][:6]:
            label = f"{fam.title()} hazard identified" if fam in ROBUST_HAZARD_FAMILIES else fam
            if label not in hazards:
                hazards.append(label)
        for ev in hazard["evidence"][:10]:
            if ev not in evidence:
                evidence.append(ev)
        if lsr == "Unknown" and hazard["lsr_votes"]:
            lsr = hazard["lsr_votes"][0]
        if not action and hazard["actions"]:
            action = hazard["actions"][0]

    # Historical case-study enrichment.
    if historical_name != "No reliable match" and historical_meta:
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_confidence
        original["historical_severity"] = historical_meta.get("severity", original.get("historical_severity", "Not established"))
        original["historical_factors"] = _merge_unique_list(original.get("historical_factors"), historical_meta.get("factors", []))
        original["consequences"] = _merge_unique_list(original.get("consequences"), historical_meta.get("consequences", []))
        original["lessons_learned"] = _merge_unique_list(original.get("lessons_learned"), historical_meta.get("lessons", []))
        original["incident_type"] = historical_meta.get("type", original.get("incident_type", "Unknown"))
        if "catastrophic" in _safe_string(historical_meta.get("severity", "")).lower():
            original["historical_risk_score"] = 95
            original["historical_risk_level"] = "CRITICAL"

    if status == "HISTORICAL INCIDENT":
        prediction = 0
        score = None
        level = "NOT ESTABLISHED"
        basis = "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # Make vague dangerous reports useful without pretending to know facts that
    # were not stated. Missing information is specific to the inferred hazard.
    missing_information = _safe_list(original.get("missing_information"))
    fams = set(hazard["families"])
    extras = []
    if "FIRE / IGNITION" in fams or "HOT WORK" in fams:
        extras += ["Ignition source/activity", "Nearby flammable material or gas", "Fire-control status"]
    if "TOXIC GAS / CHEMICAL" in fams:
        extras += ["Gas/chemical identity", "Measured concentration", "Exposure duration and ventilation status"]
    if "ELECTRICAL ENERGY" in fams:
        extras += ["Energy source/voltage", "Isolation/LOTO status", "Worker distance/exposure"]
    if "CONFINED SPACE" in fams:
        extras += ["Atmospheric readings", "Ventilation", "Entry/rescue controls"]
    if prediction == 1:
        missing_information = _merge_unique_list(missing_information, extras[:6])

    confidence = int(original.get("confidence", 20) or 20)
    if hazard["signal_score"] >= 10:
        confidence = max(confidence, 94)
    elif hazard["signal_score"] >= 7:
        confidence = max(confidence, 88)
    elif hazard["signal_score"] >= 4:
        confidence = max(confidence, 80)
    elif hazard["signal_score"] >= 3:
        confidence = max(confidence, 70)
    if historical_name != "No reliable match":
        confidence = max(confidence, 80 if historical_confidence == "HIGH" else 65)
    if status == "HISTORICAL INCIDENT":
        confidence = max(confidence, 80 if historical_confidence == "HIGH" else 65)
    confidence = min(98, confidence)

    if status == "HISTORICAL INCIDENT" and historical_name != "No reliable match":
        explanation = f"Historical incident intelligence matched the report to {historical_name}. Historical severity and lessons are shown separately from current operational risk."
    elif prediction == 1 and hazard["families"]:
        explanation = "Broad natural-language screening identified: " + ", ".join(hazard["families"][:5]) + ". Exact wording was not required."
    else:
        explanation = _safe_string(original.get("explanation", "")) or "The submitted narrative does not establish a high-consequence SIF condition."

    enhanced = dict(original)
    enhanced.update({
        "sif_prediction": int(prediction),
        "life_saving_rule": lsr,
        "hazards": hazards,
        "missing_controls": missing_controls,
        "evidence": evidence,
        "explanation": explanation,
        "recommended_action": action or original.get("recommended_action", "Have an HSE reviewer verify the task and applicable controls."),
        "incident_status": status,
        "confidence": confidence,
        "decision_basis": basis,
        "risk_score_hint": score,
        "risk_level_hint": level,
        "current_risk_score": score,
        "current_risk_level": level,
        "missing_information": missing_information,
        "hazard_families": hazard["families"],
        "hazard_signal_score": hazard["signal_score"],
        "hazard_signal_evidence": hazard["evidence"],
        "natural_language_screening": "ENHANCED / BROAD INPUT / FINAL",
    })

    if status == "HISTORICAL INCIDENT":
        enhanced["current_risk_score"] = None
        enhanced["current_risk_level"] = "NOT ESTABLISHED"
        enhanced["risk_score_hint"] = None
        enhanced["risk_level_hint"] = "NOT ESTABLISHED"

    return enhanced

# ============================================================
# FINAL SAFETY INTERPRETATION PATCH
# ============================================================
# This final wrapper intentionally sits AFTER all earlier enhancement layers.
# It fixes two presentation/decision gaps without removing any prior logic:
#   1) A recognized historical mechanism must still receive an incident/SIF
#      assessment unless the text explicitly says it is a historical case study.
#   2) Short natural-language observations should receive a grounded hazard
#      screen even when they do not contain the exact phrases used by the
#      training data.

_PRE_FINAL_ANALYZE_REPORT = analyze_report

_GENERIC_OBSERVATION_HAZARDS = {
    "FIRE / IGNITION": {
        "terms": ["fire", "flame", "smoke", "burning", "spark", "ignition", "ignited"],
        "lsr": "Hot Work Safety",
        "hazard": "Fire or uncontrolled ignition hazard",
        "action": "Control/remove the ignition source, secure the area and verify fire/flammable-material controls.",
    },
    "TOXIC GAS / CHEMICAL": {
        "terms": ["gas leak", "gas release", "gas smell", "strong gas smell", "toxic gas", "fumes", "vapour", "vapor", "chemical leak", "chemical release"],
        "lsr": "Toxic Gas Safety",
        "hazard": "Possible toxic-gas or hazardous-chemical exposure",
        "action": "Move personnel to a safe location, control the source and verify atmospheric/chemical controls.",
    },
    "ELECTRICAL ENERGY": {
        "terms": ["live wire", "live cable", "energized", "energised", "electric shock", "arc flash", "live panel", "electrical panel", "sparking wire"],
        "lsr": "Energy Isolation",
        "hazard": "Potential exposure to energized electrical energy",
        "action": "Stop exposed work and isolate/verify the electrical energy before access or maintenance.",
    },
    "WORKING AT HEIGHT": {
        "terms": ["unprotected edge", "unguarded edge", "fall hazard", "near the edge", "height", "scaffold", "ladder", "roof edge"],
        "lsr": "Working at Height",
        "hazard": "Potential fall-from-height exposure",
        "action": "Keep personnel clear of the exposure and restore approved fall/edge protection.",
    },
    "CONFINED SPACE": {
        "terms": ["confined space", "tank", "vessel", "chamber", "manhole", "inside the tank", "inside the vessel"],
        "lsr": "Confined Space Entry",
        "hazard": "Potential confined-space exposure",
        "action": "Stop/hold entry until atmosphere, ventilation, attendant and rescue controls are verified.",
    },
    "LINE OF FIRE": {
        "terms": ["suspended load", "hanging load", "under the load", "underneath the load", "line of fire", "caught between", "crane load"],
        "lsr": "Line of Fire",
        "hazard": "Potential struck-by/crush exposure",
        "action": "Remove personnel from the line-of-fire zone and establish the required exclusion area.",
    },
    "PROCESS / HYDROCARBON RELEASE": {
        "terms": ["hydrocarbon", "fuel leak", "oil leak", "flammable vapor", "flammable vapour", "well blowout", "process release", "pressure release"],
        "lsr": "Toxic Gas Safety",
        "hazard": "Potential hazardous process/hydrocarbon release",
        "action": "Control the release, isolate the process source and verify containment and monitoring controls.",
    },
    "MECHANICAL / MOVING EQUIPMENT": {
        "terms": ["moving machinery", "moving equipment", "machine guard", "rotating equipment", "caught in", "machine was running"],
        "lsr": "Bypassing Safety Controls",
        "hazard": "Potential contact with moving machinery",
        "action": "Stop exposed work and verify guarding, isolation and safe access before continuing.",
    },
    "VEHICLE / MOBILE EQUIPMENT": {
        "terms": ["forklift", "vehicle", "reversing vehicle", "mobile equipment", "vehicle near worker", "pedestrian"],
        "lsr": "Driving Safety",
        "hazard": "Potential vehicle-pedestrian interaction",
        "action": "Separate pedestrians and mobile equipment and stop movement if segregation is inadequate.",
    },
    "SPILL / SLIP": {
        "terms": ["oil spill", "fuel spill", "chemical spill", "spill on floor", "slippery floor", "slip hazard", "liquid on floor"],
        "lsr": "Unknown",
        "hazard": "Potential slip/exposure hazard from an uncontrolled spill",
        "action": "Restrict access, contain the spill and restore safe housekeeping before work continues.",
    },
    "STRUCTURAL / FALLING OBJECT": {
        "terms": ["falling object", "dropped object", "loose object", "damaged platform", "structural damage", "collapse", "unstable structure"],
        "lsr": "Line of Fire",
        "hazard": "Potential falling-object or structural exposure",
        "action": "Keep personnel clear, secure the area and have the structure/equipment inspected before work resumes.",
    },
    "RADIATION / NUCLEAR": {
        "terms": ["radiation", "radioactive", "reactor", "nuclear facility", "nuclear plant", "reactor emergency", "loss of cooling"],
        "lsr": "Unknown",
        "hazard": "Potential high-consequence nuclear/radiological hazard",
        "action": "Place the area under the applicable emergency controls and escalate immediately to qualified HSE/emergency personnel.",
    },
}

_EXPLICIT_HISTORICAL_STRONG = [
    "case study", "historical incident", "historical event", "past incident",
    "in 1984", "in 1986", "in 2011", "in 2005", "in 2013",
    "years ago", "decades ago", "lesson learned", "lessons learned",
    "became a major case study", "is widely known as", "occurred in",
    "happened in", "tragedy in", "disaster in",
]


def _final_is_explicit_history(text):
    text = _robust_normalize(text)
    return _robust_any(text, _EXPLICIT_HISTORICAL_STRONG)


def _final_generic_screen(text):
    text = _robust_normalize(text)
    safe = _safe_statement_v4(text)
    if safe and not _robust_any(text, ROBUST_FAILURE_CUES_V4):
        return {
            "families": [], "signal_score": 0, "hazards": [], "evidence": [],
            "lsr": "Unknown", "action": "", "safe": True
        }

    families = []
    hazards = []
    evidence = []
    lsr_votes = []
    actions = []
    score = 0

    for family, meta in _GENERIC_OBSERVATION_HAZARDS.items():
        hits = [term for term in meta["terms"] if term in text]
        if not hits:
            continue
        families.append(family)
        hazards.append(meta["hazard"])
        evidence.extend([f"Observed wording: {h}" for h in hits[:4]])
        if meta["lsr"] != "Unknown":
            lsr_votes.append(meta["lsr"])
        actions.append(meta["action"])
        # A single concrete hazard family is enough to establish a meaningful
        # safety signal. Multiple independent families increase priority.
        score += 4 if len(hits) == 1 else 5

    # Strong spatial/exposure wording raises a short report without requiring
    # a long sentence: "near", "exposed", "inside", "under", etc.
    exposure_words = ["near", "beside", "close to", "inside", "under", "exposed", "around", "next to", "adjacent"]
    if families and any(w in text for w in exposure_words):
        score += 2

    return {
        "families": families,
        "signal_score": score,
        "hazards": list(dict.fromkeys(hazards)),
        "evidence": list(dict.fromkeys(evidence)),
        "lsr": lsr_votes[0] if lsr_votes else "Unknown",
        "action": actions[0] if actions else "",
        "safe": False,
    }


def analyze_report(report_text):
    """Final non-destructive wrapper: broad safety screen + dual-track history."""
    result = _PRE_FINAL_ANALYZE_REPORT(report_text)
    text = _robust_normalize(report_text)

    try:
        historical_name, historical_conf, historical_meta = _enhanced_historical_match(text)
        if historical_name == "No reliable match":
            historical_name, historical_conf, historical_meta = _historical_match(text)
    except Exception:
        historical_name, historical_conf, historical_meta = "No reliable match", "NONE", {}

    generic = _final_generic_screen(text)
    explicit_history = _final_is_explicit_history(text)

    # ------------------------------------------------------------------
    # A) Pure, explicitly historical case study:
    # preserve historical intelligence AND clearly separate it from
    # today's operational risk.
    # ------------------------------------------------------------------
    if historical_name != "No reliable match" and explicit_history:
        result["incident_status"] = "HISTORICAL INCIDENT"
        result["sif_prediction"] = 0
        result["risk_score_hint"] = None
        result["risk_level_hint"] = "NOT ESTABLISHED"
        result["current_risk_score"] = None
        result["current_risk_level"] = "NOT ESTABLISHED"
        result["decision_basis"] = "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # ------------------------------------------------------------------
    # B) Historical resemblance WITHOUT explicit case-study framing:
    # treat it as an incident that must be safety-assessed. Historical
    # intelligence stays visible; it no longer suppresses SIF/risk.
    # ------------------------------------------------------------------
    elif historical_name != "No reliable match" and not explicit_history:
        result["incident_status"] = "ACTUAL INCIDENT — ALREADY OCCURRED"
        result["sif_prediction"] = 1
        if str(historical_meta.get("severity", "")).lower() == "catastrophic":
            result["risk_score_hint"] = 95
            result["risk_level_hint"] = "CRITICAL"
        else:
            result["risk_score_hint"] = max(result.get("risk_score_hint") or 0, 85)
            result["risk_level_hint"] = "HIGH"
        result["current_risk_score"] = result["risk_score_hint"]
        result["current_risk_level"] = result["risk_level_hint"]
        result["decision_basis"] = "HIGH-CONSEQUENCE EVENT + HISTORICAL CONTEXT"

    # ------------------------------------------------------------------
    # C) No historical match: use the broad natural-language safety screen
    # before accepting a low-confidence/no-evidence result.
    # ------------------------------------------------------------------
    elif historical_name == "No reliable match" and generic["families"] and not generic["safe"]:
        if generic["signal_score"] >= 9:
            score, level = 95, "CRITICAL"
        elif generic["signal_score"] >= 6:
            score, level = 85, "HIGH"
        else:
            score, level = 75, "HIGH"
        result["sif_prediction"] = 1
        result["risk_score_hint"] = score
        result["risk_level_hint"] = level
        result["current_risk_score"] = score
        result["current_risk_level"] = level
        result["incident_status"] = "CURRENT / ONGOING INCIDENT"
        result["decision_basis"] = "BROAD NATURAL-LANGUAGE SAFETY SCREEN"
        result["hazard_families"] = generic["families"]
        result["hazard_signal_score"] = generic["signal_score"]
        result["hazard_signal_evidence"] = generic["evidence"]

        hazards = _safe_list(result.get("hazards"))
        for h in generic["hazards"]:
            if h not in hazards:
                hazards.append(h)
        result["hazards"] = hazards

        evidence = _safe_list(result.get("evidence"))
        for e in generic["evidence"]:
            if e not in evidence:
                evidence.append(e)
        result["evidence"] = evidence

        if result.get("life_saving_rule", "Unknown") in {"", "Unknown", "None"}:
            result["life_saving_rule"] = generic["lsr"]
        if not _safe_string(result.get("recommended_action")):
            result["recommended_action"] = generic["action"]

    # ------------------------------------------------------------------
    # D) Historical metadata is ALWAYS additive when matched.
    # ------------------------------------------------------------------
    if historical_name != "No reliable match" and historical_meta:
        result["historical_incident"] = historical_name
        result["historical_match_confidence"] = historical_conf
        result["historical_severity"] = historical_meta.get("severity", result.get("historical_severity", "Not established"))
        result["historical_factors"] = _merge_unique_list(result.get("historical_factors"), historical_meta.get("factors", []))
        result["consequences"] = _merge_unique_list(result.get("consequences"), historical_meta.get("consequences", []))
        result["lessons_learned"] = _merge_unique_list(result.get("lessons_learned"), historical_meta.get("lessons", []))
        result["incident_type"] = historical_meta.get("type", result.get("incident_type", "Unknown"))
        result["historical_risk_score"] = 95 if str(historical_meta.get("severity", "")).lower() == "catastrophic" else result.get("historical_risk_score", 75)
        result["historical_risk_level"] = "CRITICAL" if result["historical_risk_score"] >= 90 else "HIGH"

        # For a recognized event without explicit case-study framing, enrich
        # the present result with grounded hazard evidence from the historical
        # mechanism without inventing a specific measurement/exposure.
        if not explicit_history:
            if generic["families"]:
                result["hazard_families"] = list(dict.fromkeys(result.get("hazard_families", []) + generic["families"]))
            if generic["hazards"]:
                result["hazards"] = list(dict.fromkeys(_safe_list(result.get("hazards")) + generic["hazards"]))
            if generic["evidence"]:
                result["evidence"] = list(dict.fromkeys(_safe_list(result.get("evidence")) + generic["evidence"]))
            if result.get("life_saving_rule", "Unknown") in {"", "Unknown", "None"} and generic["lsr"] != "Unknown":
                result["life_saving_rule"] = generic["lsr"]
            if not _safe_string(result.get("recommended_action")) and generic["action"]:
                result["recommended_action"] = generic["action"]

    # Keep confidence aligned with the new grounded screen.
    if historical_name != "No reliable match":
        result["confidence"] = max(int(result.get("confidence", 20) or 20), 80 if historical_conf == "HIGH" else 70)
    elif generic["signal_score"] >= 9:
        result["confidence"] = max(int(result.get("confidence", 20) or 20), 90)
    elif generic["signal_score"] >= 6:
        result["confidence"] = max(int(result.get("confidence", 20) or 20), 82)
    elif generic["signal_score"] >= 4:
        result["confidence"] = max(int(result.get("confidence", 20) or 20), 72)
    result["confidence"] = min(98, int(result.get("confidence", 20) or 20))

    if result.get("sif_prediction") == 1:
        result["evidence_sufficiency"] = "MODERATE / GROUNDED"
        if result.get("decision_basis") in {None, "", "ML BASELINE + SEMANTIC REVIEW"}:
            result["decision_basis"] = "GROUNDED NATURAL-LANGUAGE SAFETY SCREEN"

    return result

# ============================================================================
# OIL-SIF SENTINEL V5 — FINAL BROAD-LANGUAGE SAFETY REASONER
# ============================================================================
# This layer is intentionally appended after all previous project logic.
# It does not remove the ML model, semantic model, historical intelligence,
# recommendations, or existing API. It resolves the final failure mode:
# ordinary people can describe the same hazard in many different ways.
#
# Design principles:
#   * Understand concepts + relationships, not isolated keywords.
#   * Positive controls override hazard words when the report clearly says the
#     control worked, unless the same report also contains an independent hazard.
#   * Hazard words in a current observation remain actionable even when the
#     report is short.
#   * Uncertainty raises review priority without inventing facts.
#   * Historical intelligence is additive; it does not erase current risk.
#   * A bare word is not automatically a 95/100 accident probability.
#
# The score returned here is a management-priority score, not a statistical
# probability of an accident.
# ============================================================================

import re as _re_v5

_V5_NEGATIONS = [
    "no", "not", "never", "without", "none", "neither", "nor", "did not",
    "was not", "were not", "is not", "are not", "has not", "have not",
]

_V5_SAFE_CONTROL_PHRASES = [
    "proper gas testing", "proper gas test", "gas testing completed",
    "gas test completed", "completed gas testing", "completed gas test",
    "gas testing was performed", "gas test was performed",
    "atmospheric testing completed", "atmospheric test completed",
    "atmosphere was checked", "atmosphere checked", "gas levels were normal",
    "gas levels were within limits", "gas readings were normal",
    "no hazardous gas", "no hazardous gases", "no gas detected",
    "no hazardous gas detected", "no hazardous gases were detected",
    "control was effective", "controls were effective", "control verified",
    "controls verified", "safety control verified", "safety controls verified",
    "isolation verified", "isolation was verified", "zero energy verified",
    "loto applied", "lockout tagout applied", "lockout/tagout applied",
    "permit approved", "permit was approved", "permit obtained", "permit was obtained",
    "fall protection provided", "guardrail installed", "guardrail was installed",
    "safe condition confirmed", "condition was confirmed safe", "inspection was normal",
    "inspection found no", "no issue was found", "no issues were found",
    "nothing unusual", "no exposure identified", "no exposure was identified",
]

_V5_FAILURE_PHRASES = [
    "without gas testing", "without gas test", "no gas testing", "no gas test",
    "gas testing not performed", "gas testing was not performed",
    "gas test not performed", "gas test was not performed",
    "monitor failed", "monitor malfunctioned", "monitor was faulty",
    "detector failed", "detector malfunctioned", "control failed", "controls failed",
    "control was ineffective", "controls were ineffective", "control missing",
    "controls missing", "without isolation", "not isolated", "was not isolated",
    "not been isolated", "remained energized", "remained live", "still energized",
    "still live", "without permit", "permit not obtained", "permit was not obtained",
    "without harness", "without fall protection", "guardrail missing", "bypass",
    "bypassed", "defeated", "failed to", "did not work", "didn't work",
    "broken", "damaged", "leaking", "leak", "release", "released", "exposed",
]

# Large concept vocabulary. These are concept families rather than final
# decisions. Synonyms are included so normal observer phrasing has a path to
# the correct family even when the exact training-dataset wording is absent.
_V5_HAZARDS = {
    "FIRE / IGNITION": {
        "terms": ["fire", "flame", "smoke", "burning", "burnt", "spark", "sparks",
                  "ignition", "ignited", "blaze", "flash fire", "fireball", "smouldering",
                  "smoldering", "burning nearby", "something is burning", "burning material"],
        "lsr": "Hot Work Safety",
        "action": "Control the ignition source, move personnel to a safe area and verify fire/flammable-material controls.",
        "base": 4,
    },
    "TOXIC GAS / CHEMICAL": {
        "terms": ["toxic gas", "gas leak", "gas leakage", "gas release", "gas released",
                  "gas smell", "gas odour", "gas odor", "fumes", "toxic fumes", "vapour",
                  "vapor", "chemical leak", "chemical release", "poisonous gas", "h2s",
                  "hydrogen sulfide", "chlorine", "ammonia", "chemical exposure"],
        "lsr": "Toxic Gas Safety",
        "action": "Move personnel to a safe area, control the source and verify gas detection, ventilation and exposure controls.",
        "base": 5,
    },
    "ELECTRICAL ENERGY": {
        "terms": ["live wire", "live cable", "energized", "energised", "still live", "live panel",
                  "electrical panel", "electrical cable", "electric cable", "electric shock", "sparking electrical", "sparking cable",
                  "arc flash", "sparking wire", "power remained on", "current was on",
                  "exposed wire", "bare wire", "electrical fault", "electrical arcing"],
        "lsr": "Energy Isolation",
        "action": "Stop exposed work and isolate and verify the electrical energy before access or maintenance.",
        "base": 5,
    },
    "WORKING AT HEIGHT": {
        "terms": ["unprotected edge", "unguarded edge", "fall hazard", "near the edge",
                  "at height", "working at height", "work at height", "scaffold", "ladder",
                  "roof edge", "elevated platform", "high platform", "fall protection absent"],
        "lsr": "Working at Height",
        "action": "Keep personnel clear of the fall exposure and restore approved fall/edge protection.",
        "base": 4,
    },
    "CONFINED SPACE": {
        "terms": ["confined space", "confined area", "confined workspace", "confined work area", "inside vessel", "inside tank", "tank entry",
                  "entered the tank", "inside the tank", "vessel entry", "entered the vessel",
                  "inside the vessel", "inside the chamber", "chamber entry", "manhole entry",
                  "oxygen deficiency", "low oxygen", "oxygen low"],
        "lsr": "Confined Space Entry",
        "action": "Hold or stop entry until atmosphere, ventilation, attendant and rescue controls are verified.",
        "base": 4,
    },
    "LINE OF FIRE": {
        "terms": ["suspended load", "hanging load", "under the load", "underneath the load",
                  "line of fire", "caught between", "crush zone", "drop zone", "load above",
                  "falling object", "dropped object", "object fell", "struck by"],
        "lsr": "Line of Fire",
        "action": "Remove personnel from the line-of-fire zone and establish the required exclusion area.",
        "base": 5,
    },
    "DRIVING / VEHICLE": {
        "terms": ["vehicle", "forklift", "truck", "car", "mobile equipment", "reversing",
                  "reverse", "pedestrian", "blind spot", "vehicle near worker", "forklift near"],
        "lsr": "Driving Safety",
        "action": "Separate people and vehicles, stop unsafe movement and use the required traffic controls.",
        "base": 4,
    },
    "MECHANICAL / MOVING EQUIPMENT": {
        "terms": ["moving machinery", "moving machine", "moving equipment", "rotating equipment", "rotating shaft", "machine running", "machine moving",
                  "unguarded machine", "machine guard missing", "machine in motion", "moving part",
                  "caught in", "entanglement", "pinch point"],
        "lsr": "Energy Isolation",
        "action": "Stop exposed work and isolate moving/mechanical energy before access or maintenance.",
        "base": 4,
    },
    "HOT WORK": {
        "terms": ["hot work", "welding", "welder", "grinding", "cutting", "torch", "open flame",
                  "ignition source", "hot surface"],
        "lsr": "Hot Work Safety",
        "action": "Stop or control hot work until authorization, atmosphere and ignition controls are verified.",
        "base": 4,
    },
    "PROCESS / HYDROCARBON RELEASE": {
        "terms": ["hydrocarbon", "hydrocarbon release", "fuel leak", "fuel spill", "oil leak",
                  "oil spill", "flammable vapor", "flammable vapour", "process release", "pressure release",
                  "well blowout", "blowout", "loss of containment", "containment failure", "product release"],
        "lsr": "Unknown",
        "action": "Control the release, isolate the affected process and prevent personnel exposure until the area is made safe.",
        "base": 5,
    },
    "SLIP / SPILL": {
        "terms": ["spill on floor", "spill", "liquid on floor", "wet floor", "slippery floor", "slip hazard",
                  "chemical spill", "oil on floor", "fuel on floor", "pool of liquid"],
        "lsr": "Unknown",
        "action": "Restrict the area, control the spill and remove the exposure before personnel continue work.",
        "base": 3,
    },
    "STRUCTURAL / FALLING OBJECT": {
        "terms": ["structural damage", "collapsed", "collapse", "cracked structure", "crack in structure", "loose structure", "loose equipment",
                  "loose object", "object overhead", "ceiling damaged", "roof damaged", "falling debris"],
        "lsr": "Line of Fire",
        "action": "Keep personnel away from the affected structure/zone and have it assessed and secured.",
        "base": 5,
    },
    "NUCLEAR / RADIOLOGICAL": {
        "terms": ["nuclear", "reactor", "radiation", "radioactive", "radiological", "loss of cooling",
                  "cooling system failed", "reactor emergency", "reactor shutdown", "nuclear release"],
        "lsr": "Unknown",
        "action": "Place the area under applicable emergency controls and escalate to qualified HSE/emergency personnel.",
        "base": 6,
    },
}

_V5_HISTORICAL_ALIASES = {
    "Bhopal Gas Tragedy": ["bhopal", "methyl isocyanate", "mic gas", "pesticide plant", "pesticide factory"],
    "Deepwater Horizon": ["deepwater horizon", "macondo", "offshore well", "blowout preventer", "well blowout"],
    "Chernobyl Disaster": ["chernobyl", "chornobyl", "reactor 4", "reactor four"],
    "Piper Alpha Disaster": ["piper alpha", "offshore platform", "gas platform"],
    "Texas City Refinery Explosion": ["texas city", "refinery startup", "refinery explosion", "raffinate", "isomerization unit"],
    "Fukushima Daiichi Accident": ["fukushima", "fukushima daiichi", "tsunami", "loss of cooling", "loss of power"],
}

_V5_PRESENT_CUES = [
    "today", "currently", "now", "ongoing", "ongoing situation", "is present", "was observed",
    "were observed", "was seen", "were seen", "seen", "noticed", "found", "spotted", "observed",
    "worker", "workers", "person", "personnel", "team", "crew", "area", "site", "process area",
    "near", "beside", "inside", "around", "while working", "during work", "at the workplace",
]

_V5_HISTORY_CUES = [
    "historical", "history", "case study", "past incident", "past event", "previous incident",
    "previously", "years ago", "decades ago", "at that time", "in 1984", "in 1986", "in 2005",
    "in 2011", "in 2013", "occurred in", "happened in", "took place in", "was a major disaster",
    "became a major case study", "lesson learned", "lessons learned", "retrospective",
]

_V5_EVENT_CUES = [
    "explosion", "exploded", "fire", "burning", "release", "released", "leak", "leaked", "blowout",
    "collapse", "collapsed", "injury", "injured", "fatality", "fatal", "died", "death", "evacuation",
    "shutdown", "emergency", "exposed", "exposure", "loss of cooling", "loss of power",
]

_V5_UNCERTAINTY = ["may", "might", "could", "possible", "possibly", "potential", "risk of", "could be", "appears", "suspected", "concern"]
_V5_REVIEW_CUES = ["unsafe", "dangerous", "serious", "critical", "emergency", "alarm", "warning", "abnormal", "unusual", "out of control", "not safe", "unsafe condition", "unsafe situation", "safety concern", "something went wrong", "problem observed"]
_V5_STRENGTHENERS = ["near", "beside", "close to", "inside", "under", "above", "exposed", "directly", "surrounded", "adjacent", "while working"]


def _v5_norm(text):
    text = _safe_string(text).lower()
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = _re_v5.sub(r"\s+", " ", text).strip()
    return text


def _v5_phrase_present(text, phrase):
    return phrase in text


def _v5_negated(text, term):
    # Check a short window before a term for explicit negation.
    for m in _re_v5.finditer(_re_v5.escape(term), text):
        start = max(0, m.start() - 35)
        window = text[start:m.start()]
        if any(n in window for n in _V5_NEGATIONS):
            return True
    return False


def _v5_positive_control(text):
    positive = [p for p in _V5_SAFE_CONTROL_PHRASES if p in text]
    failures = [p for p in _V5_FAILURE_PHRASES if p in text]
    return positive, failures


def _v5_text_without_verified_controls(text):
    cleaned = text
    # Remove only the exact positive-control phrases so a noun inside a safe
    # statement (for example "fire extinguisher inspected") cannot be mistaken
    # for an active fire hazard.
    for phrase in sorted(_V5_SAFE_CONTROL_PHRASES, key=len, reverse=True):
        cleaned = cleaned.replace(phrase, " ")
    return _re_v5.sub(r"\s+", " ", cleaned).strip()


def _v5_extract_hazards(text):
    families, evidence, actions, lsr_votes = [], [], [], []
    family_strength = {}

    for family, meta in _V5_HAZARDS.items():
        hits = []
        for term in meta["terms"]:
            if term in text and not _v5_negated(text, term):
                hits.append(term)
        if hits:
            families.append(family)
            family_strength[family] = meta["base"] + min(3, max(0, len(hits) - 1))
            evidence.extend([f"Observed wording: {h}" for h in hits[:5]])
            actions.append(meta["action"])
            if meta["lsr"] != "Unknown":
                lsr_votes.append(meta["lsr"])

    # Relationship reasoning: a single term becomes stronger when connected to
    # an exposure or high-consequence context. This is the main hedge against
    # both keyword blindness and keyword overreaction.
    def has(*terms):
        return all(any(t in text for t in group) for group in terms)

    relationship_bonus = 0
    if has(["fire", "flame", "spark", "smoke"], ["gas", "fuel", "hydrocarbon", "chemical", "tank", "vessel"]):
        relationship_bonus += 5
        evidence.append("Ignition/fire wording is linked to a gas, fuel, hydrocarbon or chemical context.")
    if has(["gas", "toxic", "fumes", "vapour", "vapor", "chemical"], ["worker", "workers", "person", "personnel", "exposed", "breathing"]):
        relationship_bonus += 5
        evidence.append("Gas/chemical wording is linked to personnel exposure or breathing context.")
    if has(["live", "energized", "energised", "electrical", "wire", "panel", "cable"], ["worker", "workers", "maintenance", "repair", "near", "touch", "contact"]):
        relationship_bonus += 4
        evidence.append("Electrical energy wording is linked to people or maintenance activity.")
    if has(["confined", "tank", "vessel", "chamber", "manhole"], ["entered", "entry", "inside", "worker", "workers"]):
        relationship_bonus += 3
        evidence.append("Confined-space wording is linked to personnel entry or presence.")
    if has(["suspended", "hanging", "load", "object"], ["worker", "workers", "personnel", "under", "below"]):
        relationship_bonus += 4
        evidence.append("Dropped-load/line-of-fire wording is linked to personnel proximity.")

    exposure_bonus = 2 if any(x in text for x in _V5_STRENGTHENERS) else 0
    uncertainty_bonus = 1 if any(x in text for x in _V5_UNCERTAINTY) else 0
    score = min(15, sum(family_strength.values()) + relationship_bonus + exposure_bonus + uncertainty_bonus)

    # Generic safety language is treated as a review signal, not a fabricated
    # hazard. This catches genuinely concerning but underspecified reports such
    # as "unsafe situation near process equipment" without inventing fire/gas/etc.
    if not families and any(c in text for c in _V5_REVIEW_CUES):
        evidence.append("General safety-concern wording detected; the specific hazard remains to be confirmed.")
        score = max(score, 2)

    return {
        "families": families,
        "evidence": list(dict.fromkeys(evidence)),
        "actions": list(dict.fromkeys(actions)),
        "lsr_votes": lsr_votes,
        "signal_score": score,
        "family_strength": family_strength,
        "uncertain": uncertainty_bonus > 0,
        "review_signal": any(c in text for c in _V5_REVIEW_CUES),
    }


def _v5_historical_match(text):
    # First try the project's richer matcher. Then use an additional semantic
    # clue matcher for cases where the project's matcher is cautious.
    try:
        name, conf, meta = _enhanced_historical_match(text)
        if name != "No reliable match":
            return name, conf, meta
    except Exception:
        pass

    try:
        name, conf, meta = _historical_match(text)
        if name != "No reliable match":
            return name, conf, meta
    except Exception:
        pass

    # Weighted clue matching; a single generic word is never enough.
    candidates = []
    for name, aliases in _V5_HISTORICAL_ALIASES.items():
        hits = [a for a in aliases if a in text]
        if len(hits) >= 2 or any(a in text for a in ["methyl isocyanate", "macondo", "reactor 4", "piper alpha", "texas city", "fukushima daiichi"]):
            candidates.append((len(hits), name, hits))

    if not candidates:
        return "No reliable match", "NONE", {}
    candidates.sort(reverse=True)
    _, name, hits = candidates[0]
    # Reuse any metadata already defined in the project, if available.
    meta = {}
    try:
        for item in globals().get("HISTORICAL_SIGNATURES", []):
            if isinstance(item, dict) and item.get("name") == name:
                meta = item
                break
    except Exception:
        pass
    return name, ("HIGH" if len(hits) >= 2 else "MEDIUM"), meta


def _v5_explicit_history(text):
    return any(c in text for c in _V5_HISTORY_CUES)


def _v5_current_observation(text):
    present = any(c in text for c in _V5_PRESENT_CUES)
    event = any(c in text for c in _V5_EVENT_CUES)
    future = any(c in text for c in ["may", "might", "could", "risk of", "possible", "potential"])
    return present or event or future


def _v5_control_status(text, hazards):
    positives, failures = _v5_positive_control(text)
    # A positive phrase like "proper gas testing" is meaningful evidence that
    # the stated control was performed. Failures win when both occur.
    if failures:
        return "MISSING / INADEQUATE", positives, failures
    if positives:
        return "PRESENT / VERIFIED", positives, failures
    # Common positive modifiers can express a control even when the exact
    # phrase is new.
    positive_modifiers = ["proper", "properly", "correctly", "successfully", "adequately", "verified", "cleared", "passed", "within limits", "within acceptable limits"]
    if any(m in text for m in positive_modifiers) and any(c in text for c in ["test", "testing", "inspection", "isolation", "permit", "guard", "harness", "detector", "monitor"]):
        return "PRESENT / VERIFIED", ["positive control modifier + safety-control term"], []
    return "NOT ESTABLISHED", positives, failures


def _v5_safe_control_only(text, hazards, failures, controls):
    if failures or not controls:
        return False
    # A control-only narrative should not become SIF just because it contains
    # the name of the hazard being controlled (e.g. "proper gas testing").
    independent_text = _v5_text_without_verified_controls(text)
    independent_hazard = 0
    hazard_words = [
        "leak", "leaking", "release", "exposed", "exposure", "explosion", "fire", "flame",
        "smoke", "spark", "injured", "injury", "fatal", "died", "failure", "failed", "missing",
        "without", "malfunction", "energized", "energised", "live wire", "live panel",
    ]
    for w in hazard_words:
        if w in independent_text and not _v5_negated(independent_text, w):
            independent_hazard += 1
    return independent_hazard == 0


def _v5_decide(text, hazard, control_status, historical_name, explicit_history, original):
    score = hazard["signal_score"]
    families = hazard["families"]
    failures = control_status == "MISSING / INADEQUATE"
    controls = control_status == "PRESENT / VERIFIED"
    safe_only = _v5_safe_control_only(text, families, [], controls)

    # Strongly expressed safe controls take priority only when no independent
    # hazard/event is stated.
    if safe_only:
        return 0, 20, "LOW", "VERIFIED CONTROL / NO INDEPENDENT HIGH-CONSEQUENCE EXPOSURE"

    # Explicitly framed historical case study: retain history, separate today's
    # operational state. This is the only case where current risk stays N/E.
    if historical_name != "No reliable match" and explicit_history and not _v5_current_observation(text):
        return 0, None, "NOT ESTABLISHED", "HISTORICAL CASE + CURRENT OPERATIONAL RISK NOT ESTABLISHED"

    # High-consequence combinations.
    fire = any(x in text for x in ["fire", "flame", "spark", "burning", "ignition"])
    gas = any(x in text for x in ["gas", "toxic", "fumes", "vapour", "vapor", "chemical"])
    hydro = any(x in text for x in ["hydrocarbon", "fuel", "oil", "flammable"])
    electrical = any(x in text for x in ["energized", "energised", "live wire", "live cable", "live panel", "electric shock", "arc flash"])
    actual_event = any(x in text for x in ["explosion", "exploded", "fire occurred", "was injured", "were injured", "fatality", "died", "collapsed", "blowout"])
    exposure = any(x in text for x in ["exposed", "exposure", "breathing", "worker", "workers", "personnel", "near", "inside", "contact", "entered"])
    confinement = any(x in text for x in ["confined", "tank", "vessel", "chamber", "manhole"])

    critical = False
    if score >= 10:
        critical = True
    if fire and (gas or hydro):
        critical = True
    if (gas or hydro) and exposure and any(x in text for x in ["leak", "release", "toxic", "fumes", "gas"]):
        critical = True
    if electrical and exposure:
        critical = True
    if actual_event and any(x in text for x in ["explosion", "blowout", "fatality", "died", "major", "serious"]):
        critical = True
    if confinement and failures and exposure:
        critical = True

    # A historical event described without case-study framing should still be
    # scored as a high-consequence event; history is displayed separately.
    if historical_name != "No reliable match" and not explicit_history:
        if critical or score >= 6:
            return 1, 95 if critical else 85, "CRITICAL" if critical else "HIGH", "HIGH-CONSEQUENCE EVENT + HISTORICAL CONTEXT"
        return 1, 75, "HIGH", "HISTORICAL MECHANISM + GROUNDED SAFETY EVIDENCE"

    if critical:
        return 1, 95, "CRITICAL", "MULTI-SIGNAL HIGH-CONSEQUENCE HAZARD"
    if score >= 6:
        return 1, 85, "HIGH", "BROAD NATURAL-LANGUAGE HAZARD SCREEN"
    if score >= 3:
        return 1, 75, "HIGH", "CONCRETE NATURAL-LANGUAGE HAZARD DETECTED"

    # Generic concern language without a concrete hazard family is a review
    # signal, not evidence that should be promoted by the underlying SVM.
    if hazard.get("review_signal") and not families:
        return 0, 50, "MEDIUM", "SAFETY CONCERN DETECTED / SPECIFIC HAZARD NEEDS HSE CONFIRMATION"

    # Let the trained model contribute only when it has supporting fields.
    if original.get("sif_prediction", 0) == 1 and (original.get("hazards") or original.get("evidence") or original.get("missing_controls")):
        return 1, 60, "MEDIUM", "ML SIGNAL + LIMITED GROUNDED EVIDENCE"

    # A genuinely short but meaningful observation with hazard vocabulary gets a
    # grounded high/medium result. General danger wording without a specific
    # hazard gets a REVIEW-REQUIRED result instead of pretending it is safe.
    if hazard.get("review_signal"):
        return 0, 50, "MEDIUM", "SAFETY CONCERN DETECTED / SPECIFIC HAZARD NEEDS HSE CONFIRMATION"
    return 0, 20, "LOW", "INSUFFICIENT GROUNDED HAZARD EVIDENCE"


def _v5_missing_info(families, text):
    out = []
    fs = set(families)
    if "FIRE / IGNITION" in fs or "HOT WORK" in fs:
        out += ["Exact ignition source", "Nearby flammable material/gas", "Fire-control status"]
    if "TOXIC GAS / CHEMICAL" in fs:
        out += ["Gas/chemical identity", "Measured concentration", "Exposure duration / ventilation"]
    if "ELECTRICAL ENERGY" in fs:
        out += ["Voltage/energy source", "Isolation/LOTO status", "Worker exposure/distance"]
    if "CONFINED SPACE" in fs:
        out += ["Atmospheric readings", "Ventilation status", "Attendant/rescue controls"]
    if "WORKING AT HEIGHT" in fs:
        out += ["Height", "Edge/fall-protection status", "Harness/anchor status"]
    if "LINE OF FIRE" in fs:
        out += ["Load/object details", "Exclusion-zone status", "Personnel position"]
    return list(dict.fromkeys(out))[:9]


_PRE_V5_ANALYZE = analyze_report


def analyze_report(report_text):
    """Final public analyzer: broad natural-language + historical dual-track."""
    original = _PRE_V5_ANALYZE(report_text)
    text = _v5_norm(report_text)

    historical_name, historical_conf, historical_meta = _v5_historical_match(text)
    hazard = _v5_extract_hazards(text)
    control_status, positive_controls, failures = _v5_control_status(text, hazard)
    explicit_history = _v5_explicit_history(text)
    current_observation = _v5_current_observation(text)

    prediction, score, level, basis = _v5_decide(
        text, hazard, control_status, historical_name, explicit_history, original
    )

    # If the sentence names a present observation and a historical mechanism,
    # current safety assessment wins over the history-only framing.
    if historical_name != "No reliable match" and current_observation and hazard["signal_score"] >= 3:
        if not explicit_history or any(c in text for c in ["observed", "seen", "noticed", "found", "currently", "now", "worker", "workers"]):
            p2, s2, l2, b2 = _v5_decide(text, hazard, control_status, historical_name, False, original)
            prediction, score, level, basis = p2, s2, l2, b2 + " + HISTORICAL CONTEXT"

    # Positive-control safeguard comes AFTER the broad hazard screen so that
    # "proper gas testing" is not mistaken for a gas hazard, while a sentence
    # such as "proper gas testing detected toxic gas" remains dangerous.
    independent_failure = bool(failures)
    event_text = _v5_text_without_verified_controls(text)
    independent_event = any(x in event_text for x in ["leak", "leaking", "release", "released", "explosion", "exploded", "injured", "fatality", "died", "exposed", "fire", "flame", "spark", "energized", "energised", "live wire"])
    if control_status == "PRESENT / VERIFIED" and not independent_failure and not independent_event and prediction == 1:
        prediction, score, level = 0, 20, "LOW"
        basis = "VERIFIED CONTROL / NO INDEPENDENT HIGH-CONSEQUENCE EXPOSURE"

    # Build grounded fields without discarding semantic/ML outputs.
    hazards = _safe_list(original.get("hazards"))
    evidence = _safe_list(original.get("evidence"))
    missing_controls = _safe_list(original.get("missing_controls"))
    action = _safe_string(original.get("recommended_action", ""))

    if prediction == 1:
        for fam in hazard["families"]:
            label = f"{fam.title()} hazard identified"
            if label not in hazards:
                hazards.append(label)
        for ev in hazard["evidence"]:
            if ev not in evidence:
                evidence.append(ev)
        if hazard["lsr_votes"]:
            lsr = hazard["lsr_votes"][0]
        else:
            lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"
        if not action and hazard["actions"]:
            action = hazard["actions"][0]
    else:
        lsr = _safe_string(original.get("life_saving_rule", "Unknown")) or "Unknown"

    if control_status == "PRESENT / VERIFIED" and not independent_failure and not independent_event:
        hazards = []
        missing_controls = []
        evidence = list(dict.fromkeys(evidence + ["A safety control was explicitly described as performed/verified."]))
        lsr = "Unknown"
        action = "Maintain the verified control and record the relevant measured/inspection evidence."

    # Historical information is ALWAYS additive.
    if historical_name != "No reliable match" and historical_meta:
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_conf
        original["historical_severity"] = historical_meta.get("severity", original.get("historical_severity", "Not established"))
        original["historical_factors"] = _merge_unique_list(original.get("historical_factors"), historical_meta.get("factors", []))
        original["consequences"] = _merge_unique_list(original.get("consequences"), historical_meta.get("consequences", []))
        original["lessons_learned"] = _merge_unique_list(original.get("lessons_learned"), historical_meta.get("lessons", []))
        original["incident_type"] = historical_meta.get("type", original.get("incident_type", "Historical industrial incident"))
        original["historical_risk_score"] = 95 if "catastrophic" in _safe_string(historical_meta.get("severity", "")).lower() else original.get("historical_risk_score", 75)
        original["historical_risk_level"] = "CRITICAL" if original["historical_risk_score"] >= 90 else "HIGH"
    elif historical_name != "No reliable match":
        original["historical_incident"] = historical_name
        original["historical_match_confidence"] = historical_conf

    missing_information = _merge_unique_list(original.get("missing_information"), _v5_missing_info(hazard["families"], text))

    # Confidence is evidence confidence, not accident probability.
    confidence = int(original.get("confidence", 20) or 20)
    if hazard["signal_score"] >= 10:
        confidence = max(confidence, 94)
    elif hazard["signal_score"] >= 6:
        confidence = max(confidence, 88)
    elif hazard["signal_score"] >= 3:
        confidence = max(confidence, 78)
    if historical_name != "No reliable match":
        confidence = max(confidence, 82 if historical_conf == "HIGH" else 72)
    confidence = min(98, confidence)

    if historical_name != "No reliable match" and explicit_history and not current_observation:
        explanation = f"Historical incident intelligence matched the report to {historical_name}. Historical severity and lessons are shown separately; current operational risk is not inferred from the historical case alone."
    elif prediction == 1 and hazard["families"]:
        explanation = "Natural-language safety reasoning identified " + ", ".join(hazard["families"][:6]) + " from the report wording and its context."
    elif control_status == "PRESENT / VERIFIED":
        explanation = "The report describes a safety control as properly performed or verified, without an independent high-consequence exposure."
    else:
        explanation = _safe_string(original.get("explanation", "")) or "The report does not contain enough grounded evidence to establish a high-consequence SIF condition."

    enhanced = dict(original)
    enhanced.update({
        "sif_prediction": int(prediction),
        "life_saving_rule": lsr,
        "hazards": list(dict.fromkeys(hazards)),
        "missing_controls": list(dict.fromkeys(missing_controls)),
        "evidence": list(dict.fromkeys(evidence)),
        "explanation": explanation,
        "recommended_action": action or original.get("recommended_action", "Have an HSE reviewer verify the task and applicable controls."),
        "incident_status": ("HISTORICAL INCIDENT" if historical_name != "No reliable match" and explicit_history and not current_observation else ("ACTUAL INCIDENT — ALREADY OCCURRED" if any(x in text for x in ["explosion", "exploded", "injured", "fatality", "died", "collapsed", "blowout"]) else ("POTENTIAL HAZARD" if prediction == 1 else ("ROUTINE / NORMAL SAFETY ACTIVITY" if control_status == "PRESENT / VERIFIED" and not independent_event else "UNCLEAR")))),
        "control_status": control_status,
        "confidence": confidence,
        "decision_basis": basis,
        "risk_score_hint": score,
        "risk_level_hint": level,
        "current_risk_score": score,
        "current_risk_level": level,
        "missing_information": missing_information,
        "hazard_families": hazard["families"],
        "hazard_signal_score": hazard["signal_score"],
        "hazard_signal_evidence": hazard["evidence"],
        "natural_language_screening": "V5 / BROAD CONCEPT + CONTEXT + NEGATION + CONTROL REASONING",
        "input_interpretation": {
            "hazard_families": hazard["families"],
            "positive_controls": positive_controls,
            "failed_controls": failures,
            "historical_match": historical_name if historical_name != "No reliable match" else None,
            "historical_confidence": historical_conf,
            "explicit_history": explicit_history,
            "current_observation": current_observation,
        },
    })

    return enhanced
