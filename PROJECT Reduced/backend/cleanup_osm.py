import csv
import re

#load then filter the CSV
print("Cleaning OSM features CSV...")
rows_kept = 0
rows_removed = 0

valid_rows = []
with open('osm_features_sample.csv', 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    valid_rows.append(header)
    
    for row in reader:
        code = row[0] if row else ''
        #keep valid LSOA codes
        if re.match(r'^[EW]\d{8}$', code):
            valid_rows.append(row)
            rows_kept += 1
        else:
            rows_removed += 1

#write cleaned CSV
with open('osm_features_sample.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(valid_rows)

print(f"Kept: {rows_kept} valid LSOA entries")
print(f"Removed: {rows_removed} invalid entries")
print(f"Total: {len(valid_rows)-1} data rows")
