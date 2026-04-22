import spacy

# load model once (VERY IMPORTANT)
nlp = spacy.load("en_core_web_sm")


def extract_entities(text):
    doc = nlp(text)

    people = []
    organizations = []
    locations = []

    for ent in doc.ents:
        if ent.label_ == "PERSON":
            people.append(ent.text)
        elif ent.label_ == "ORG":
            organizations.append(ent.text)
        elif ent.label_ in ["GPE", "LOC"]:
            locations.append(ent.text)

    return {
        "people": list(set(people)),
        "organizations": list(set(organizations)),
        "locations": list(set(locations))
    }