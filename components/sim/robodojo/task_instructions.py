# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Natural-language observable completion criteria for all 54 RoboDojo tasks.

Every entry describes only observable physical end-state requirements (including
whether the arms must return to their initial poses and/or open both grippers)
so the agent understands the task's acceptance standard without leaking numeric
thresholds, coordinates, or internal simulator identifiers.
"""

from __future__ import annotations

ROBODOJO_COMPLETION_CRITERIA: dict[str, str] = {
    "align_blocks": (
        "All three blocks are pushed with the set square into a straight, aligned row "
        "without lifting any block off the table, and both arms return to their initial poses."
    ),
    "arrange_largest_number": (
        "All digit tiles are placed upright and facing forward on the pads from left to right "
        "in descending order to form the largest possible number, and both arms return to their initial poses."
    ),
    "arrange_largest_number_random": (
        "All digit tiles are placed upright and facing forward on the pads from left to right "
        "in descending order to form the largest possible number, and both arms return to their initial poses."
    ),
    "build_tower": (
        "The lower wooden board rests horizontally across two upright pillar blocks, two more "
        "upright pillar blocks rest on that board supporting the upper wooden board, the two "
        "remaining blocks are stacked upright and aligned on top of the upper board, and both "
        "arms return to their initial poses."
    ),
    "classify_objects": (
        "Every object is sorted by category and settled inside its matching basket among the "
        "three baskets, and both arms return to their initial poses."
    ),
    "classify_objects_by_language": (
        "Every object is settled inside the specified basket for its category, and both arms "
        "return to their initial poses."
    ),
    "cover_blocks": (
        "First cover the three blocks one by one from left to right with the inverted cups "
        "without displacing the blocks, then uncover them in red, green, and blue order while "
        "keeping all cups inverted, and return both arms to their initial poses."
    ),
    "deposit_coin": (
        "The coin is inserted completely inside the coin bank, and both arms return to their "
        "initial poses."
    ),
    "fasten_screws": (
        "Each screw is inserted and threaded upright into the nut of the matching color, both "
        "grippers are open, and both arms return to their initial poses."
    ),
    "fill_egg_holder": (
        "All four eggs are placed inside the egg holder, the lid is closed completely, and both "
        "arms return to their initial poses."
    ),
    "fill_pen_holder": (
        "All four pens are inserted tip-down inside the pen holder, the pen holder stands "
        "upright on the table, and both arms return to their initial poses."
    ),
    "fold_clothes": (
        "Both sleeves are folded inward across the chest first, then the bottom hem is folded "
        "up and aligned with the shoulder line, both grippers are open, and both arms return "
        "to their initial poses."
    ),
    "fold_clothes_random": (
        "Both sleeves are folded inward across the chest first, then the bottom hem is folded "
        "up and aligned with the shoulder line, both grippers are open, and both arms return "
        "to their initial poses."
    ),
    "general_pickup": (
        "The named target object is lifted cleanly above the table surface."
    ),
    "hang_mugs": (
        "All three mugs are suspended by their handles on the elevated hooks of the mug rack, "
        "and both arms return to their initial poses."
    ),
    "hang_mugs_random": (
        "All three mugs are suspended by their handles on the elevated hooks of the mug rack, "
        "and both arms return to their initial poses."
    ),
    "imitate_sorting_sequence": (
        "Keep both arms at their initial poses while the demonstrator arm places the five "
        "reference objects into its basket; afterward place the five matching objects into "
        "your basket in the exact same order, and return both arms to their initial poses."
    ),
    "insert_key": (
        "The key is inserted upright into the keyhole and turned to the unlocked orientation."
    ),
    "insert_tubes": (
        "All three tubes are inserted upright into the slots of the tube rack, and both arms "
        "return to their initial poses."
    ),
    "make_kong": (
        "Keep both arms at their initial poses while the opponent arm acts; flip only the three "
        "tiles in your hand that match the discarded tile face up while keeping all other hand "
        "tiles upright, place the replacement tile upright in your hand, and open both grippers."
    ),
    "make_toast": (
        "Two slices of bread are placed upright into the two toaster slots while the remaining "
        "two slices stay on the bread shelf, the toaster lever is pressed fully down, and both "
        "arms return to their initial poses."
    ),
    "make_toast_random": (
        "Two slices of bread are placed upright into the two toaster slots while the remaining "
        "two slices stay on the bread shelf, the toaster lever is pressed fully down, and both "
        "arms return to their initial poses."
    ),
    "match_and_pick_from_conveyor": (
        "The matching target object on the conveyor is lifted cleanly above the belt."
    ),
    "organize_table": (
        "The mouse rests aligned on the mouse pad, the keyboard rests upright inside the desk "
        "frame, the figurine stands on its stand, the alarm clock rests on top of the drawer, "
        "all remaining miscellaneous items are placed inside the drawer, and both arms return "
        "to their initial poses."
    ),
    "pack_objects_into_box": (
        "The box stays aligned on the table, all objects are placed inside the box with their "
        "front sides facing left, and both arms return to their initial poses."
    ),
    "pack_objects_into_box_random": (
        "The box stays aligned on the table, all objects are placed inside the box with their "
        "front sides facing left, and both arms return to their initial poses."
    ),
    "pick_from_conveyor_by_image": (
        "The matching target object from the conveyor rests inside the basket while the basket "
        "is held elevated above the table."
    ),
    "play_Xylophone": (
        "Hold the mallet and strike every xylophone key in sequence from left to right, lifting "
        "the mallet cleanly above the keys between consecutive strikes."
    ),
    "play_stacking_toy": (
        "All stacking toy pieces are threaded cleanly onto their matching pegs on the base, "
        "and both arms return to their initial poses."
    ),
    "play_tic_tac_toe": (
        "Keep both arms at their initial poses whenever the opponent arm is moving; take turns "
        "placing pieces neatly inside the board cells until all nine cells are filled."
    ),
    "plug_in_charger": (
        "The charger is plugged upright and firmly into the power strip socket, and both arms "
        "return to their initial poses."
    ),
    "pour_balls_into_vase": (
        "All seven balls from the cup are poured inside the vase, the cup is set back upright, "
        "and both arms return to their initial poses."
    ),
    "pour_by_language": (
        "Pour the liquid from each specified bottle completely into its corresponding bowl in "
        "the stated order, setting each bottle back upright and returning the arm to its "
        "initial pose between pours."
    ),
    "pour_liquid_into_cup": (
        "The liquid from the bottle is poured completely into the cup and the bottle is set "
        "back upright."
    ),
    "pour_liquid_into_cup_random": (
        "The liquid from the bottle is poured completely into the cup and the bottle is set "
        "back upright."
    ),
    "press_by_number": (
        "Press and fully release the first red button the exact number of times shown on its "
        "card, press and release the blue confirmation button, press and fully release the "
        "second red button the exact number of times shown on its card, press and release the "
        "blue confirmation button once more without extra presses, and return both arms to "
        "their initial poses."
    ),
    "push_T": (
        "The T-shaped block is slid across the table without lifting it until its position and "
        "orientation align cleanly with the gray T-shaped pad, and both arms return to their "
        "initial poses."
    ),
    "push_T_random": (
        "The T-shaped block is slid across the table without lifting it until its position and "
        "orientation align cleanly with the gray T-shaped pad, and both arms return to their "
        "initial poses."
    ),
    "put_bottles_into_dustbin": (
        "All four bottles are placed inside the dustbin, and both arms return to their initial poses."
    ),
    "solve_equation": (
        "The correct missing number or operator tile is placed upright and facing forward on "
        "the empty pad to make the equation true, and both arms return to their initial poses."
    ),
    "sort_nesting_dolls_by_size": (
        "All five nesting dolls stand upright in a straight horizontal row from left to right "
        "ordered from smallest to largest, and both arms return to their initial poses."
    ),
    "sort_nesting_dolls_by_size_random": (
        "All five nesting dolls stand upright in a straight horizontal row from left to right "
        "ordered from smallest to largest, and both arms return to their initial poses."
    ),
    "stack_blocks": (
        "All three blocks are stacked vertically on top of one another, and both arms return "
        "to their initial poses."
    ),
    "stack_blocks_by_language": (
        "All three blocks are stacked vertically from bottom to top in the exact stated color "
        "order, and both arms return to their initial poses."
    ),
    "stack_blocks_random": (
        "All three blocks are stacked vertically on top of one another, and both arms return "
        "to their initial poses."
    ),
    "stack_bowls": (
        "All three bowls are stacked upright and nested on top of one another, and both arms "
        "return to their initial poses."
    ),
    "stack_bowls_random": (
        "All three bowls are stacked upright and nested on top of one another, and both arms "
        "return to their initial poses."
    ),
    "store_laptop_and_headphones": (
        "The headphones hang by their headband on the headphone stand cradle, the laptop lid "
        "is closed completely and the laptop stands upright inside the vertical laptop stand, "
        "and both arms return to their initial poses."
    ),
    "store_laptop_and_headphones_random": (
        "The headphones hang by their headband on the headphone stand cradle, the laptop lid "
        "is closed completely and the laptop stands upright inside the vertical laptop stand, "
        "and both arms return to their initial poses."
    ),
    "store_tools_in_toolbox": (
        "The hammer, pliers, tape measure, and wrench are each seated neatly in their matching "
        "slot inside the toolbox, and both arms return to their initial poses."
    ),
    "swap_T": (
        "The two T-shaped blocks swap places so each occupies the other's original position "
        "and orientation, and both arms return to their initial poses."
    ),
    "swap_blocks": (
        "Swap the two blocks in three moves using the empty mat, pressing and fully releasing "
        "the button once after each move (move one block to the empty mat, press button; move "
        "the other block to the vacated mat, press button; move the first block to the "
        "remaining mat, press button without extra presses), and return both arms to their "
        "initial poses."
    ),
    "sweep_blocks": (
        "The dustpan rests flat and upright on the table to the left of the broom with all "
        "blocks swept onto the dustpan, and both arms return to their initial poses."
    ),
    "sweep_blocks_random": (
        "The dustpan rests flat and upright on the table to the left of the broom with all "
        "blocks swept onto the dustpan, and both arms return to their initial poses."
    ),
}


def enrich_robodojo_instruction(base_instruction: str, task_name: str | None) -> str:
    """Append natural-language observable completion criteria for ``task_name``."""
    cleaned = base_instruction.strip()
    # Fix missing space typo in upstream stack_blocks_by_language ("order ofblue").
    cleaned = cleaned.replace("order ofblue", "order of blue")
    cleaned = cleaned.replace("order ofgreen", "order of green")
    cleaned = cleaned.replace("order ofred", "order of red")
    cleaned = cleaned.replace("order ofyellow", "order of yellow")
    cleaned = cleaned.replace("order oforange", "order of orange")
    cleaned = cleaned.replace("order ofcyan", "order of cyan")
    if not task_name:
        return cleaned
    criteria = ROBODOJO_COMPLETION_CRITERIA.get(str(task_name))
    if not criteria or "Completion criteria:" in cleaned:
        return cleaned
    sep = "" if cleaned.endswith((".", "!", "?")) else "."
    return f"{cleaned}{sep} Completion criteria: {criteria}"
