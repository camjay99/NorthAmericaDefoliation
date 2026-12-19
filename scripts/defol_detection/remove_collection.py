import ee

ee.Initialize(project="ee-cjc378")

collection_id = "projects/ee-cjc378/assets/defoliation_score_North_America"
assets = ee.data.listAssets({"parent": collection_id}).get("assets", [])

# 1. Dry run: print assets to be deleted
for asset in assets:
    print("Would delete:", asset["name"])

# 2. Uncomment to permanently delete each child asset
for asset in assets:
    ee.data.deleteAsset(asset["name"])
