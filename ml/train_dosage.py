"""
Builds/trains the telemetry-driven fertilizer dosage knowledge & regression artifact.
"""

import argparse
import json
from pathlib import Path

DOSAGE_RULES = {
    "version": "dosage-agronomy-v1",
    "severity_multipliers": {
        "Mild": 1.0,
        "Moderate": 1.25,
        "Severe": 1.5,
    },
    "stage_multipliers": {
        "Seedling": 0.75,
        "Vegetative": 1.0,
        "Tillering": 1.15,
        "Flowering": 1.1,
        "Maturity": 0.6,
    },
    "disease_protocols": {
        "Rice_Bacterial_Leaf_Blight": [
            {"product": "Copper Oxychloride 50% WP", "base_per_acre": 500.0, "unit": "g", "reason": "Bactericidal foliar spray"},
            {"product": "Muriate of Potash (MOP)", "base_per_acre": 15.0, "unit": "kg", "reason": "Boosts cell-wall resistance"},
        ],
        "Rice_Brown_Spot": [
            {"product": "Mancozeb 75% WP", "base_per_acre": 400.0, "unit": "g", "reason": "Controls Bipolaris oryzae"},
            {"product": "NPK 19:19:19 Water Soluble", "base_per_acre": 2.0, "unit": "kg", "reason": "Corrects nutrient stress"},
        ],
        "Rice_Leaf_Smut": [
            {"product": "Propiconazole 25% EC", "base_per_acre": 200.0, "unit": "ml", "reason": "Systemic fungicide for leaf smut"},
            {"product": "Zinc Sulphate Heptahydrate", "base_per_acre": 5.0, "unit": "kg", "reason": "Micronutrient recovery"},
        ],
        "Rice_Blast": [
            {"product": "Tricyclazole 75% WP", "base_per_acre": 120.0, "unit": "g", "reason": "Targeted blast control"},
            {"product": "Potassium Silicate Foliar", "base_per_acre": 250.0, "unit": "ml", "reason": "Strengthens leaf epidermis"},
        ],
        "Tomato_Early_Blight": [
            {"product": "Azoxystrobin + Difenoconazole", "base_per_acre": 200.0, "unit": "ml", "reason": "Broad-spectrum blight control"},
            {"product": "Calcium Nitrate", "base_per_acre": 5.0, "unit": "kg", "reason": "Improves foliar vigor"},
        ],
        "Tomato_Late_Blight": [
            {"product": "Metalaxyl + Mancozeb", "base_per_acre": 500.0, "unit": "g", "reason": "Oomycete late blight control"},
            {"product": "NPK 13:0:45 (Potassium Nitrate)", "base_per_acre": 2.5, "unit": "kg", "reason": "Supports recovery"},
        ],
        "Healthy_Leaf": [
            {"product": "Neem Oil 1500 ppm (Preventive)", "base_per_acre": 300.0, "unit": "ml", "reason": "Preventive pest/fungal shield"},
            {"product": "NPK 19:19:19 Maintenance", "base_per_acre": 1.5, "unit": "kg", "reason": "Balanced vegetative nutrition"},
        ],
    },
}


def build_dosage_artifact(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(DOSAGE_RULES, indent=2), encoding="utf-8")
    print(f"Saved dosage model artifact to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Agronomy Dosage Artifact")
    parser.add_argument("--output", type=Path, default=Path("ml/artifacts/dosage_model.json"))
    args = parser.parse_args()
    build_dosage_artifact(args.output)
