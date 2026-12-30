import csv
from pathlib import Path

CELEBA_DIR = Path(__file__).resolve().parent / "celeba"

def extract_celeba_attributes(input_file=CELEBA_DIR / "Anno/list_attr_celeba.txt", output_file=CELEBA_DIR / "celeba_parsed_annotations.csv"):
    with open(input_file, "r", encoding="utf-8") as file:
        total_files = int(file.readline())
        attributes = file.readline().split()

        male_index = attributes.index("Male")
        smiling_index = attributes.index("Smiling")

        results = []
        for idx, line in enumerate(file):
            if idx % 100 == 0:
                print("Processing image number: ", idx)

            values = line.split()

            if not values:
                continue

            filename = values[0]
            male_value = int(values[male_index + 1])
            smiling_value = int(values[smiling_index + 1])
            results.append({
                "image": filename.replace(".jpg", ".png"),
                "male": 0 if male_value == -1 else 1, # if male then male_value == 1, if female = 0
                "smiling": 0 if smiling_value == -1 else 1
            })

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "male", "smiling"],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved results to: {output_file}")

    return results


if __name__ == "__main__":
    data = extract_celeba_attributes()
    for item in data[:5]:
        print(item)


