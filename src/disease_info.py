"""
disease_info.py
===============
Knowledge base for 100 diseases: descriptions, causes, symptoms, precautions,
medicines (general examples only), specialists, diet, and lifestyle advice.

DISCLAIMER: This information is for educational purposes only. Always consult
a qualified medical professional for diagnosis and treatment.

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations
from typing import Dict, Any

DISCLAIMER = (
    "⚠️ MEDICAL DISCLAIMER: This AI system is for educational and informational "
    "purposes only. It is NOT a substitute for professional medical advice, diagnosis, "
    "or treatment. Always consult a qualified healthcare provider for any medical concerns."
)


DISEASE_INFO: Dict[str, Dict[str, Any]] = {
    "panic disorder": {
        "description": "A type of anxiety disorder characterized by recurrent, unexpected panic attacks — sudden surges of overwhelming fear with intense physical symptoms.",
        "causes": ["Genetic predisposition", "Major life stress", "Brain chemistry imbalance", "Trauma or abuse history"],
        "key_symptoms": ["Palpitations", "Shortness of breath", "Chest tightness", "Dizziness", "Fear of losing control"],
        "precautions": ["Practice deep breathing", "Avoid caffeine and alcohol", "Regular exercise", "Cognitive behavioral therapy (CBT)"],
        "medicines_general": ["SSRIs (e.g., sertraline)", "Benzodiazepines (short-term)", "Beta-blockers"],
        "specialist": "Psychiatrist / Psychologist",
        "diet": ["Avoid caffeine", "Limit sugar", "Eat balanced meals", "Stay hydrated"],
        "lifestyle": ["Mindfulness meditation", "Yoga", "Regular sleep schedule", "Support groups"],
        "emergency_signs": ["Chest pain lasting > 20 min", "First-time severe attack", "Fainting"],
        "risk_level": "medium",
    },
    "vaginitis": {
        "description": "Inflammation of the vagina, often caused by infection, which can result in discharge, itching, and pain.",
        "causes": ["Bacterial vaginosis", "Yeast infection (Candida)", "Trichomonas", "Low estrogen levels"],
        "key_symptoms": ["Vaginal itching", "Abnormal discharge", "Vaginal odor", "Painful urination"],
        "precautions": ["Good hygiene", "Avoid douching", "Wear breathable underwear", "Safe sex practices"],
        "medicines_general": ["Metronidazole (bacterial)", "Antifungals (yeast)", "Antiparasitic agents"],
        "specialist": "Gynecologist",
        "diet": ["Probiotic-rich foods", "Low sugar diet", "Plenty of water"],
        "lifestyle": ["Avoid scented products", "Loose-fitting clothing", "Regular gynecological checkups"],
        "emergency_signs": ["High fever with discharge", "Severe pelvic pain"],
        "risk_level": "low",
    },
    "acute pancreatitis": {
        "description": "Sudden inflammation of the pancreas, ranging from mild discomfort to a life-threatening illness.",
        "causes": ["Gallstones", "Heavy alcohol use", "High triglycerides", "Certain medications"],
        "key_symptoms": ["Severe upper abdominal pain", "Nausea", "Vomiting", "Fever", "Rapid pulse"],
        "precautions": ["Avoid alcohol completely", "Low-fat diet", "Stay hydrated", "Treat gallstones"],
        "medicines_general": ["IV fluids", "Pain management", "Antibiotics if infected"],
        "specialist": "Gastroenterologist",
        "diet": ["Clear liquids initially", "Low-fat meals", "Small frequent meals", "No alcohol"],
        "lifestyle": ["Complete alcohol abstinence", "Weight management", "Regular follow-ups"],
        "emergency_signs": ["Severe unrelenting pain", "High fever", "Jaundice", "Collapse"],
        "risk_level": "high",
    },
    "asthma": {
        "description": "A chronic respiratory disease where airways narrow and swell, producing extra mucus, making breathing difficult.",
        "causes": ["Allergens (pollen, dust)", "Air pollution", "Exercise", "Respiratory infections", "Genetic factors"],
        "key_symptoms": ["Wheezing", "Shortness of breath", "Chest tightness", "Coughing (especially at night)"],
        "precautions": ["Identify and avoid triggers", "Use prescribed inhalers", "Monitor peak flow", "Get flu vaccine"],
        "medicines_general": ["Bronchodilators (salbutamol)", "Inhaled corticosteroids", "Leukotriene modifiers"],
        "specialist": "Pulmonologist / Allergist",
        "diet": ["Anti-inflammatory foods", "Vitamin D-rich foods", "Omega-3 fatty acids"],
        "lifestyle": ["Regular moderate exercise", "Air purifier at home", "Breathing exercises"],
        "emergency_signs": ["Severe breathlessness", "Blue lips/fingernails", "No relief from inhaler"],
        "risk_level": "medium",
    },
    "pneumonia": {
        "description": "Infection that inflames air sacs in one or both lungs, which may fill with fluid or pus.",
        "causes": ["Bacteria (Streptococcus pneumoniae)", "Viruses (influenza, COVID-19)", "Fungi", "Aspiration"],
        "key_symptoms": ["Cough with phlegm", "Fever and chills", "Shortness of breath", "Chest pain", "Fatigue"],
        "precautions": ["Pneumococcal vaccine", "Flu vaccine", "Good hygiene", "Avoid smoking"],
        "medicines_general": ["Antibiotics", "Antivirals", "Fever reducers", "Cough suppressants"],
        "specialist": "Pulmonologist / Internal Medicine",
        "diet": ["High protein foods", "Vitamin C-rich fruits", "Warm broths", "Adequate hydration"],
        "lifestyle": ["Complete bed rest", "Quit smoking", "Deep breathing exercises"],
        "emergency_signs": ["Rapid breathing", "Confusion", "Low blood pressure", "Cyanosis"],
        "risk_level": "high",
    },
    "depression": {
        "description": "A common and serious mood disorder characterized by persistent sadness and loss of interest in activities.",
        "causes": ["Brain chemistry", "Genetics", "Trauma or abuse", "Major life changes", "Chronic illness"],
        "key_symptoms": ["Persistent sadness", "Loss of interest", "Fatigue", "Sleep changes", "Concentration issues"],
        "precautions": ["Seek therapy early", "Build social connections", "Regular exercise", "Avoid alcohol"],
        "medicines_general": ["SSRIs (fluoxetine, sertraline)", "SNRIs", "Tricyclic antidepressants"],
        "specialist": "Psychiatrist / Psychologist",
        "diet": ["Omega-3 fatty acids", "Complex carbohydrates", "Avoid alcohol", "Vitamin B-rich foods"],
        "lifestyle": ["Regular exercise", "Mindfulness", "Social support", "Adequate sleep"],
        "emergency_signs": ["Suicidal thoughts", "Self-harm", "Complete inability to function"],
        "risk_level": "medium",
    },
    "diabetes": {
        "description": "A metabolic disease causing high blood sugar due to insulin deficiency or resistance.",
        "causes": ["Insulin resistance", "Pancreatic dysfunction", "Genetics", "Obesity", "Physical inactivity"],
        "key_symptoms": ["Frequent urination", "Excessive thirst", "Fatigue", "Blurred vision", "Slow healing"],
        "precautions": ["Monitor blood glucose", "Healthy diet", "Regular exercise", "Foot care"],
        "medicines_general": ["Metformin", "Insulin", "GLP-1 agonists", "SGLT-2 inhibitors"],
        "specialist": "Endocrinologist",
        "diet": ["Low glycemic index foods", "High fiber diet", "Limit sugars", "Portion control"],
        "lifestyle": ["Regular exercise", "Weight management", "Stress reduction", "Smoking cessation"],
        "emergency_signs": ["Very low blood sugar", "Diabetic ketoacidosis", "Hyperosmolar state"],
        "risk_level": "medium",
    },
    "heart attack": {
        "description": "A medical emergency where blood flow to part of the heart is blocked, causing muscle damage.",
        "causes": ["Coronary artery disease", "Blood clot", "Plaque rupture", "Coronary spasm"],
        "key_symptoms": ["Chest pain/pressure", "Pain radiating to arm/jaw", "Shortness of breath", "Sweating", "Nausea"],
        "precautions": ["Control blood pressure", "Manage cholesterol", "No smoking", "Regular exercise"],
        "medicines_general": ["Aspirin", "Thrombolytics", "Beta-blockers", "Statins", "ACE inhibitors"],
        "specialist": "Cardiologist",
        "diet": ["Heart-healthy diet", "Low sodium", "Low saturated fat", "Rich in fruits and vegetables"],
        "lifestyle": ["Cardiac rehabilitation", "Stress management", "No smoking", "Weight control"],
        "emergency_signs": ["ALL SYMPTOMS ARE EMERGENCY — Call 911 immediately"],
        "risk_level": "high",
    },
    "urinary tract infection": {
        "description": "An infection in any part of the urinary system — kidneys, ureters, bladder, or urethra.",
        "causes": ["Bacteria (E. coli)", "Sexual activity", "Urinary tract abnormalities", "Catheter use"],
        "key_symptoms": ["Burning urination", "Frequent urges", "Cloudy urine", "Pelvic pain", "Fever"],
        "precautions": ["Drink plenty of water", "Urinate after sex", "Wipe front to back", "Avoid holding urine"],
        "medicines_general": ["Nitrofurantoin", "Trimethoprim-sulfamethoxazole", "Fosfomycin"],
        "specialist": "Urologist / General Practitioner",
        "diet": ["Plenty of water", "Cranberry juice", "Avoid caffeine and alcohol"],
        "lifestyle": ["Good hygiene", "Cotton underwear", "Regular urination", "Avoid irritating products"],
        "emergency_signs": ["High fever with chills", "Back pain", "Nausea/vomiting", "Confusion in elderly"],
        "risk_level": "medium",
    },
    "conjunctivitis": {
        "description": "Inflammation or infection of the transparent membrane (conjunctiva) lining the eyelid and eyeball.",
        "causes": ["Viral infection", "Bacterial infection", "Allergens", "Chemical exposure", "Contact lenses"],
        "key_symptoms": ["Red eyes", "Watery discharge", "Itching", "Gritty sensation", "Crusting"],
        "precautions": ["Frequent handwashing", "Avoid touching eyes", "Don't share towels", "Discard old eye makeup"],
        "medicines_general": ["Antibiotic eye drops (bacterial)", "Antihistamine drops (allergic)", "Lubricating drops"],
        "specialist": "Ophthalmologist",
        "diet": ["Vitamin A-rich foods", "Omega-3 fatty acids"],
        "lifestyle": ["Remove contact lenses", "Warm compresses", "Avoid allergens"],
        "emergency_signs": ["Vision loss", "Severe pain", "Photophobia", "Cornea involvement"],
        "risk_level": "low",
    },
    "sepsis": {
        "description": "A life-threatening organ dysfunction caused by a dysregulated host response to infection.",
        "causes": ["Bacterial infection", "Viral infection", "Fungal infection", "Pneumonia", "UTI", "Abdominal infections"],
        "key_symptoms": ["High fever or low temperature", "Rapid heart rate", "Rapid breathing", "Confusion", "Organ failure"],
        "precautions": ["Prevent and treat infections early", "Vaccinations", "Good wound care", "ICU monitoring"],
        "medicines_general": ["IV antibiotics", "IV fluids", "Vasopressors", "Oxygen therapy"],
        "specialist": "Intensivist / Infectious Disease Specialist",
        "diet": ["IV nutrition in ICU", "High calorie when recovering"],
        "lifestyle": ["Immediate hospitalization required"],
        "emergency_signs": ["ALL SYMPTOMS ARE EMERGENCY — Call 911 immediately"],
        "risk_level": "high",
    },
    "appendicitis": {
        "description": "Inflammation of the appendix, a finger-shaped pouch attached to the large intestine.",
        "causes": ["Blockage by fecal matter", "Foreign body", "Infection", "Parasites"],
        "key_symptoms": ["Pain around navel moving to lower right", "Nausea/vomiting", "Fever", "Loss of appetite"],
        "precautions": ["Seek immediate medical care", "High-fiber diet may help prevention"],
        "medicines_general": ["Antibiotics (pre-surgery)", "Surgery (appendectomy)"],
        "specialist": "General Surgeon",
        "diet": ["Light diet post-surgery", "High fiber for prevention"],
        "lifestyle": ["Immediate surgical consultation required"],
        "emergency_signs": ["Severe abdominal pain", "Rigid abdomen", "High fever — Emergency surgery needed"],
        "risk_level": "high",
    },
    "strep throat": {
        "description": "A bacterial infection that causes a sore, scratchy throat. Caused by group A Streptococcus bacteria.",
        "causes": ["Streptococcus pyogenes bacteria", "Close contact with infected person", "Contaminated surfaces"],
        "key_symptoms": ["Severe sore throat", "Difficulty swallowing", "Fever", "Red swollen tonsils", "Headache"],
        "precautions": ["Wash hands frequently", "Avoid sharing utensils", "Cover mouth when coughing"],
        "medicines_general": ["Penicillin", "Amoxicillin", "Azithromycin (if allergic)"],
        "specialist": "General Practitioner / ENT",
        "diet": ["Warm liquids", "Soft foods", "Ice cream/cold items for soothing", "Honey and lemon tea"],
        "lifestyle": ["Rest", "Gargle warm salt water", "Stay home to avoid spreading"],
        "emergency_signs": ["Difficulty breathing", "Drooling", "Stiff neck", "Rash (scarlet fever)"],
        "risk_level": "low",
    },
    "common cold": {
        "description": "A viral infection of the upper respiratory tract, primarily affecting the nose and throat.",
        "causes": ["Rhinovirus", "Coronavirus", "RSV", "Contact with infected person"],
        "key_symptoms": ["Runny nose", "Sneezing", "Sore throat", "Cough", "Mild fever", "Congestion"],
        "precautions": ["Wash hands", "Avoid close contact with sick people", "Don't touch face"],
        "medicines_general": ["Decongestants", "Antihistamines", "Pain relievers", "Cough suppressants"],
        "specialist": "General Practitioner",
        "diet": ["Chicken soup", "Warm fluids", "Honey-lemon tea", "Vitamin C-rich foods"],
        "lifestyle": ["Rest", "Stay hydrated", "Humidifier use", "Steam inhalation"],
        "emergency_signs": ["High fever > 103°F", "Severe headache", "Shortness of breath"],
        "risk_level": "low",
    },
    "hypertensive heart disease": {
        "description": "Heart problems that occur when high blood pressure forces the heart to pump harder for a long time.",
        "causes": ["Chronic high blood pressure", "Coronary artery disease", "Genetic factors", "Obesity", "Diabetes"],
        "key_symptoms": ["Shortness of breath", "Chest pain", "Fatigue", "Swollen ankles", "Irregular heartbeat"],
        "precautions": ["Monitor and control blood pressure", "Reduce salt intake", "No smoking", "Limit alcohol"],
        "medicines_general": ["ACE inhibitors", "Beta-blockers", "Diuretics", "Calcium channel blockers"],
        "specialist": "Cardiologist",
        "diet": ["DASH diet", "Low sodium", "Low saturated fat", "Plenty of fruits and vegetables"],
        "lifestyle": ["Regular exercise", "Stress management", "Weight control", "No smoking"],
        "emergency_signs": ["Chest pain", "Sudden shortness of breath", "Very high BP reading"],
        "risk_level": "high",
    },
    "gout": {
        "description": "A type of arthritis characterized by sudden, severe attacks of pain, swelling, redness in joints.",
        "causes": ["High uric acid (hyperuricemia)", "Purine-rich diet", "Alcohol", "Obesity", "Kidney disease"],
        "key_symptoms": ["Intense joint pain (big toe most common)", "Redness", "Swelling", "Warmth", "Limited motion"],
        "precautions": ["Reduce purine-rich foods", "Stay hydrated", "Limit alcohol", "Maintain healthy weight"],
        "medicines_general": ["NSAIDs (ibuprofen)", "Colchicine", "Corticosteroids", "Allopurinol (prevention)"],
        "specialist": "Rheumatologist",
        "diet": ["Avoid red meat and shellfish", "Limit alcohol", "Drink plenty of water", "Low-fat dairy"],
        "lifestyle": ["Weight loss", "Regular exercise", "Avoid diuretics if possible", "Regular checkups"],
        "emergency_signs": ["Fever with joint pain", "Multiple joints affected simultaneously"],
        "risk_level": "medium",
    },
    "eczema": {
        "description": "A condition that makes skin red, inflamed, and itchy. Commonly develops in childhood.",
        "causes": ["Genetic factors", "Immune system dysfunction", "Environmental triggers", "Skin barrier issues"],
        "key_symptoms": ["Dry itchy skin", "Rash", "Scaly patches", "Skin thickening", "Oozing/crusting"],
        "precautions": ["Moisturize regularly", "Identify and avoid triggers", "Use gentle soaps", "Avoid scratching"],
        "medicines_general": ["Topical corticosteroids", "Antihistamines", "Immunosuppressants", "Biologics (dupilumab)"],
        "specialist": "Dermatologist",
        "diet": ["Anti-inflammatory foods", "Omega-3 fatty acids", "Probiotic foods", "Identify food triggers"],
        "lifestyle": ["Short lukewarm showers", "Fragrance-free products", "Cotton clothing", "Stress management"],
        "emergency_signs": ["Widespread skin infection", "Fever", "Rapid worsening"],
        "risk_level": "low",
    },
    "psoriasis": {
        "description": "A chronic autoimmune skin disease that speeds up the life cycle of skin cells.",
        "causes": ["Immune system dysfunction", "Genetics", "Triggers: stress, infections, medications"],
        "key_symptoms": ["Red patches with silvery scales", "Dry cracked skin", "Itching", "Joint pain"],
        "precautions": ["Moisturize daily", "Avoid triggers", "Quit smoking", "Limit alcohol"],
        "medicines_general": ["Topical corticosteroids", "Vitamin D analogs", "Biologics", "Methotrexate"],
        "specialist": "Dermatologist",
        "diet": ["Anti-inflammatory diet", "Omega-3 rich foods", "Turmeric", "Avoid alcohol"],
        "lifestyle": ["Phototherapy", "Stress management", "Regular moisturizing"],
        "emergency_signs": ["Widespread redness", "Pustular psoriasis", "Fever"],
        "risk_level": "medium",
    },
    "multiple sclerosis": {
        "description": "A disease in which the immune system eats away at the protective covering of nerves.",
        "causes": ["Autoimmune process", "Genetic susceptibility", "Environmental factors", "Viral infections"],
        "key_symptoms": ["Numbness/weakness in limbs", "Vision problems", "Fatigue", "Coordination issues", "Bladder problems"],
        "precautions": ["Avoid heat exposure", "Manage fatigue", "Physical therapy", "Mental health support"],
        "medicines_general": ["Interferons", "Glatiramer acetate", "Natalizumab", "Corticosteroids (relapse)"],
        "specialist": "Neurologist",
        "diet": ["Anti-inflammatory diet", "Vitamin D supplementation", "Omega-3 fatty acids"],
        "lifestyle": ["Physical therapy", "Occupational therapy", "Energy conservation techniques"],
        "emergency_signs": ["Sudden vision loss", "Sudden weakness", "Severe relapse symptoms"],
        "risk_level": "high",
    },
    "gallstone": {
        "description": "Hardened deposits of digestive fluid that can form in the gallbladder.",
        "causes": ["Excess cholesterol in bile", "Too much bilirubin", "Incomplete gallbladder emptying", "Obesity"],
        "key_symptoms": ["Sudden pain in upper right abdomen", "Nausea", "Vomiting", "Pain between shoulder blades"],
        "precautions": ["Maintain healthy weight", "Eat regular meals", "High fiber diet", "Avoid crash diets"],
        "medicines_general": ["Pain relievers", "Ursodiol (dissolve stones)", "Surgery (cholecystectomy)"],
        "specialist": "Gastroenterologist / General Surgeon",
        "diet": ["Low-fat diet", "High fiber", "Regular meal schedule", "Avoid prolonged fasting"],
        "lifestyle": ["Gradual weight loss", "Regular exercise", "Avoid rapid weight loss"],
        "emergency_signs": ["Severe constant pain", "Fever and chills", "Yellowing of skin or eyes"],
        "risk_level": "medium",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT FALLBACK for diseases not explicitly in the knowledge base
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DISEASE_INFO: Dict[str, Any] = {
    "description": "A medical condition requiring professional diagnosis and treatment.",
    "causes": ["Various medical and environmental factors"],
    "key_symptoms": ["See a doctor for proper symptom evaluation"],
    "precautions": ["Consult a healthcare professional", "Follow prescribed treatment", "Rest and stay hydrated"],
    "medicines_general": ["Consult your doctor for appropriate medication"],
    "specialist": "General Practitioner",
    "diet": ["Balanced, nutritious diet", "Stay hydrated", "Avoid processed foods"],
    "lifestyle": ["Adequate rest", "Regular follow-ups with doctor", "Avoid self-medication"],
    "emergency_signs": ["Severe symptoms", "Rapid deterioration", "Chest pain", "Difficulty breathing"],
    "risk_level": "medium",
}


def get_disease_info(disease_name: str) -> Dict[str, Any]:
    """
    Retrieve information for a given disease name.

    Parameters
    ----------
    disease_name : str  (raw lowercase disease name from the dataset)

    Returns
    -------
    dict with disease information fields.
    Falls back to DEFAULT_DISEASE_INFO if disease not found.
    """
    name_lower = disease_name.strip().lower()

    # Direct lookup
    if name_lower in DISEASE_INFO:
        return DISEASE_INFO[name_lower]

    # Partial match
    for key in DISEASE_INFO:
        if key in name_lower or name_lower in key:
            return DISEASE_INFO[key]

    return DEFAULT_DISEASE_INFO


def get_all_disease_names() -> list:
    """Return sorted list of all diseases in the knowledge base."""
    return sorted(DISEASE_INFO.keys())


def get_emergency_diseases() -> list:
    """Return list of diseases marked as high risk."""
    return [k for k, v in DISEASE_INFO.items() if v.get("risk_level") == "high"]
