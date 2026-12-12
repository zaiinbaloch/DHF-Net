DHF-Net split manifest (34,484 rows = every image in the final dataset)

image                       file name in the final dataset
crop, class                 24 classes = cotton 10 + wheat 14 ("Healthy" exists for each crop)
partition                   train / val / test
source_dataset              source of the image; "unrecorded" = the source folder was not tracked for that file (8,168 originals and 5,539 augmented copies)
source_class_folder         class folder name in the source dataset before unification
family_id                   duplicate/near-duplicate family (pHash distance <= 10). Every family sits in ONE partition (checked: 17,155 families, 0 split)
source_augmented_filename   True if the file name marks it as already augmented in the source dataset
added_by_our_augmentation   True for the 15,092 augmented copies added by us, train partition only
original_image              original file the row derives from
sha256                      hash of the image

Counts: train 26,714 (11,622 original + 15,092 augmented), val 3,884, test 3,886.
