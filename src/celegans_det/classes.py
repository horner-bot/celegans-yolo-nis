"""Class definitions shared by training, inference, NIS adapters and docs."""
CLASS_NAMES = ["viable_embryo", "nonviable_embryo", "worm"]
CLASS_IDS = {n: i for i, n in enumerate(CLASS_NAMES)}
# RGB colours used for overlays and for GA3/NIS binary layer colours.
CLASS_COLORS = {
    "viable_embryo": (0, 255, 0),
    "nonviable_embryo": (255, 0, 255),
    "worm": (0, 200, 255),
}
