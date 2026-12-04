import json

FILE = "data/chunks_fixed.json"

with open(FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Avoid adding the same focused chunk twice
if not any(c.get("chunk_type") == "ambulance_focused" for c in chunks):

    ambulance_chunk = {
        "source": "apollo_handbook.pdf",
        "page": 5,
        "text": (
            "PATIENT TRANSPORT AND AMBULANCE SERVICES. "
            "Apollo Hospitals Bangalore provides 24-hour ambulance "
            "services for medical emergencies. The hospital also provides "
            "a 24x7 ambulance service. A wheelchair or stretcher is "
            "provided upon arrival if required. Lifts are available "
            "for patient convenience."
        ),
        "chunk_type": "ambulance_focused"
    }

    chunks.append(ambulance_chunk)

    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)

    print("Focused ambulance chunk added!")

else:
    print("Focused ambulance chunk already exists.")

print("Total chunks:", len(chunks))
