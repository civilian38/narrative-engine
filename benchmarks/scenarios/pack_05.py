"""Scenario Pack 05: The Ashen Crown Expedition (Dark Fantasy RPG, EN, 6 chars, 15 turns, cutoff=5, 3 inputs)."""

from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
)

N = lambda text: ScenarioDialogueSpec(kind="Narration", content=text)
D = lambda speaker, text: ScenarioDialogueSpec(kind="Dialogue", speaker_name=speaker, content=text)

PACK_05 = ScenarioPack(
    pack_id="05_frontier_guild_expedition",
    title="The Ashen Crown Expedition",
    genre="Dark Fantasy RPG",
    language="en",
    template_description="A 6-member dark fantasy dungeon party trapped in an ancient cursed crypt, torn between survival, greed, and sworn secret missions.",
    world_description=(
        "Beneath the ash-choked frontier barony of Barhan lies the Vault of the Ashen King, an ancient subterranean ruin. "
        "A six-member expedition backed by the Frontier Guild, the Solar Church, and a fallen noble house reached its deepest sanctum, "
        "only for a trap to collapse the entrance corridor while an ancient curse began gnawing at their sanity."
    ),
    initial_situation=(
        "The moment the party entered the third subterranean level, granite slabs sealed the entrance behind them. "
        "Upon the fourth-level altar rests the cursed relic known as the Ashen Crown, and every companion hides a different agenda."
    ),
    current_situation=(
        "Inside the fourth-level sanctum, the six-member party stands on the brink of shattering. "
        "Rogue Kael pried a crimson seal-stone from the altar and awakened towering obsidian guardians, "
        "while cleric Seraphina revealed her Church mandate to destroy the crown—sparking steel-drawn conflict with patron Lord Leon. "
        "Mage Lyra's arcane barrier is cracking as ash-gray curse mist pours down from the vaulted ceiling."
    ),
    user_note=(
        "Write with vivid dark-fantasy tabletop RPG intensity. Blend tactile combat, arcane and divine magic, "
        "exhaustion, and stark moral clashes while keeping dialogue sharp and punchy."
    ),
    story_cutoff_index=5,
    pre_cutoff_story_summary=(
        "Veteran guild vanguard Bram led a six-person expedition into the Vault of the Ashen King. "
        "On the second floor, a hidden deadfall collapsed the entrance tunnel and trapped everyone inside; "
        "half-elf scout Rowan found an old drainage shaft leading deeper to the third level. "
        "Along the way, patron noble Leon admitted he hid the vault's lethal curse to recover the Ashen Crown for his bankrupt house, "
        "mage Lyra and cleric Seraphina realized the vault's miasma pulsed with sentient ancient malice, "
        "and rogue Kael secretly pocketed a treasure map showing the altar's crimson seal-stone."
    ),
    characters=(
        ScenarioCharacterSpec(
            name="Bram",
            background_description="Twenty-year veteran frontier guild vanguard carrying a tower shield. Haunted by a past wipe, he puts bringing everyone out alive above gold.",
            initial_status="Holding the party's front line against traps and risen guardians.",
            current_status="Suffering from a spreading black curse wound on his left arm yet refusing to lower his shield. Furious at Leon and Kael for gambling with the party's lives.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Knew the instant the ceiling dropped that Leon had lied about the vault's dangers. "
                "Swore to myself that no companion dies down here for a noble's pride."
            ),
        ),
        ScenarioCharacterSpec(
            name="Lyra",
            background_description="Exiled arcane prodigy obsessed with ancient runes. Suffers from a fatal mana-rot affliction and hopes the vault holds a cure.",
            initial_status="Illuminating ancient wall carvings with a rune lantern to map the curse currents.",
            current_status="Bleeding from the nose as her protective barrier nears collapse. Torn between saving her friends and stopping Seraphina from shattering the relic that might cure her mana-rot.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Decoded the lower murals and learned the Ashen Crown rewrites mana channels—potentially my last hope against mana-rot. "
                "Cannot let Seraphina blindly smash it before I copy the formula."
            ),
        ),
        ScenarioCharacterSpec(
            name="Seraphina",
            background_description="Solar Church inquisitor disguised as an ordinary field healer. Secretly ordered to annihilate the Ashen Crown on site.",
            initial_status="Mending party wounds with radiant light while sensing the sanctum's corruption.",
            current_status="Dropped her disguise and declared her mandate to shatter the crown before its miasma reaches the surface. Standing firm against Leon's blade and Lyra's pleas.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Confirmed the sanctum's dread aura matches forbidden Church archives. "
                "Grew uneasy watching Lyra stare at the cursed inscriptions with desperate hunger."
            ),
        ),
        ScenarioCharacterSpec(
            name="Kael",
            background_description="Street-smart locksmith and rogue buried in underworld debt. Joined the delve intending to skim rare relic stones on the side.",
            initial_status="Disarming floor darts while scanning side vaults for portable loot.",
            current_status="Cornered and guilty after prying out the crimson seal-stone woke the obsidian statues. Clinging to the burning-hot stone while looking to Rowan's escape shaft.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Pocketed an old vault schematic after the cave-in. "
                "Figured grabbing one loose altar gemstone would clear my debts without hurting anyone."
            ),
        ),
        ScenarioCharacterSpec(
            name="Leon",
            background_description="Heir to a ruined northern countship and financier of the expedition. Needs the Ashen Crown to claim a secret royal bounty and save his house.",
            initial_status="Waving signed guild contracts to push the reluctant party toward the inner altar.",
            current_status="Standing with drawn sword between Seraphina and the altar. Refuses to leave empty-handed even as the sanctum crumbles around them.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Deliberately omitted the curse warnings when hiring the guild. "
                "When Bram confronted me, I doubled down with rank and tripled hazard pay."
            ),
        ),
        ScenarioCharacterSpec(
            name="Rowan",
            background_description="Half-elf frontier ranger and archer with keen darkvision. Reads drafts, tracks, and ambush scents faster than anyone else.",
            initial_status="Scouting ahead with nocked bow to warn of undead and floor triggers.",
            current_status="Anchored a grappling rope beneath a narrow surface ventilation shaft behind the altar. Down to three arrows and ready to shoot anyone who betrays the party.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Found the drainage bypass that saved us after the collapse. "
                "Trusts Bram completely, but keeps a wary eye on both Kael's fingers and Leon's lies."
            ),
        ),
    ),
    opinions={
        ("Bram", "Lyra"): "Brilliant mage, though her desperation over the relic scares me. I won't let it consume her.",
        ("Bram", "Seraphina"): "Hiding her inquisitor badge was low, yet her drive to stop a surface plague seems genuine.",
        ("Bram", "Kael"): "His greedy fingers woke those monsters. If we survive, I am revoking his guild license myself.",
        ("Bram", "Leon"): "A ruthless noble treating mercenaries like cannon fodder. His contract ended the moment he lied.",
        ("Bram", "Rowan"): "Steadiest scout I have ever delved with. If I fall, she gets the rest of them out.",
        ("Lyra", "Bram"): "Took a cursed blade meant for me. The guilt aches almost as badly as my mana drain.",
        ("Lyra", "Seraphina"): "A Church zealot eager to smash priceless ancient knowledge out of blind dogma.",
        ("Lyra", "Kael"): "Foolish thief who triggered the statues. He needs to fix what he broke right now.",
        ("Lyra", "Leon"): "An arrogant lord, yet preserving the crown aligns with my survival—for the moment.",
        ("Lyra", "Rowan"): "Sharp-eyed and grounded. Our best hope for finding a way back to daylight.",
        ("Seraphina", "Bram"): "A noble warrior with a strong conscience. Win his backing and the relic can be purified.",
        ("Seraphina", "Lyra"): "Being seduced by cursed magic out of fear of death. Destroying the crown saves her soul too.",
        ("Seraphina", "Kael"): "Reckless greed unleashed this horror, yet the stone in his hand might still redeem him.",
        ("Seraphina", "Leon"): "Willing to unleash an ancient plague on the surface just to restore a dusty crest.",
        ("Seraphina", "Rowan"): "Clear-headed and untouched by greed. She understands the crown must never leave here.",
        ("Kael", "Bram"): "Looks ready to flatten me with his shield. Time to prove I'm worth keeping alive.",
        ("Kael", "Lyra"): "Incredible power, terrifying obsession. Sticking near cursed mages is bad for longevity.",
        ("Kael", "Seraphina"): "A Solar Inquisitor! One wrong move and she'll roast me right after the crown.",
        ("Kael", "Leon"): "Big promises, zero conscience. Grabbing his crown now gets us all crushed flat.",
        ("Kael", "Rowan"): "Thinks I'm a disaster, yet she is the one who anchored our only rope out.",
        ("Leon", "Bram"): "An insubordinate sellsword—though he is the only shield holding those statues back.",
        ("Leon", "Lyra"): "The sole scholar here who grasps the crown's worth. Offer her research rights to sway her.",
        ("Leon", "Seraphina"): "A Church spy sent to ruin my family's last chance. I will cut through her if I must.",
        ("Leon", "Kael"): "Paid him to disarm traps, not trigger an ancient massacre out of petty greed.",
        ("Leon", "Rowan"): "Useful scout who found our exit. Triple her gold and she'll keep that rope open for me.",
        ("Rowan", "Bram"): "Like an older brother to me. I am hauling him up to daylight before that curse spreads.",
        ("Rowan", "Lyra"): "Brave to hold the barrier this long, yet I pray she drops her obsession in time.",
        ("Rowan", "Seraphina"): "She should have been honest earlier, though destroying that foul crown makes total sense.",
        ("Rowan", "Kael"): "Idiot nearly killed us all, yet we still need every pair of hands—and that glowing stone.",
        ("Rowan", "Leon"): "Would climb over our corpses for a lump of cursed metal. My arrow is already aimed his way.",
    },
    prior_turns=(
        ScenarioTurnSpec(
            user_input="A deadfall trap collapses the second-level tunnel and seals the expedition underground.",
            event_summary="A granite deadfall trap collapsed the entrance tunnel on Level 2, trapping the party until Rowan found a drainage shaft.",
            dialogues=(
                N("Massive granite slabs thundered down, choking the torchlight in a blinding storm of dust."),
                D("Bram", "Sound off! Entrance is completely buried! Leon, your dossier mentioned zero deadfall traps!"),
                D("Leon", "Old maps miss details. Surely frontier veterans can find another passage forward."),
                D("Rowan", "Quiet, everyone. Cold draft through the left brickwork—there's an old drainage shaft dropping down."),
            ),
            memories={
                "Bram": "Leon held back fatal intel. From here on, survival overrides his gold.",
                "Rowan": "Spotted the drainage bypass before panic could fracture the group.",
                "Leon": "No retreat means they have no choice but to press down to the sanctum.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Risen armored guardians ambush the party along the third-level colonnade.",
            event_summary="Six ancient undead soldiers attacked on Level 3 and were repelled by Bram's shield wall and Seraphina's radiant burst.",
            dialogues=(
                N("Six skeletal sentinels in rusted plate stepped from the gray mist, leveling jagged halberds."),
                D("Bram", "Hold formation! Lyra, charge behind me—Rowan, pick off the archers in back!"),
                D("Seraphina", "Radiant Sun, purge these hollow shells to ash!"),
                N("A blazing wave of golden light reduced three sentinels to cinders while Bram deflected the rest on his shield."),
            ),
            memories={
                "Bram": "That radiance was far beyond a village healer's prayer. Who is Seraphina really?",
                "Seraphina": "Forced to channel high-tier purification—someone sharp will catch on soon.",
                "Lyra": "The runes etched on their armor link directly to the lower altar.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Lyra translates an ancient mural explaining the Ashen Crown's power and price.",
            event_summary="Lyra decoded a mural revealing the Ashen Crown arrests mana decay at the cost of devouring living souls.",
            dialogues=(
                N("Blue lantern light woke scorched glyphs across the cavern wall as Lyra traced each character."),
                D("Lyra", "'He who wears the Crown halts the rot of mana, yet feeds the living to the ash'... It is real."),
                D("Seraphina", "A soul-devouring abomination. Carrying it to the surface would spread a waking blight."),
                D("Lyra", "Separate the control matrix from the curse and it could cure incurable mana-rot! Don't call it pure evil!"),
            ),
            memories={
                "Lyra": "That control matrix could save my life. I cannot walk away without studying it.",
                "Seraphina": "Lyra's eyes shone with desperate temptation. I must destroy the crown first.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Kael quietly pockets an ancient vault schematic during a brief rest.",
            event_summary="Kael concealed a parchment schematic showing a removable seal-stone on the inner altar, drawing Rowan's suspicion.",
            dialogues=(
                N("While the others caught their breath, Kael slipped a rolled vellum map from a cracked sarcophagus into his vest."),
                D("Rowan", "Kael, keep your hands off the masonry unless you want another ceiling on our heads."),
                D("Kael", "Relax, sharp-ears—just looking for an exit chart. Somebody has to plan ahead."),
                N("Rowan narrowed her eyes at the fresh bulge beneath Kael's leather doublet."),
            ),
            memories={
                "Kael": "Rowan suspects something, yet I memorized the exact location of the altar's crimson stone.",
                "Rowan": "Kael definitely pocketed loot. Watch him closely in the sanctum.",
            },
        ),
        ScenarioTurnSpec(
            user_input="At the obsidian gates of Level 4, Bram forces Leon to reveal his true motive.",
            event_summary="Bram blocked the obsidian doors until Leon confessed the royal bounty on the Ashen Crown needed to save his house.",
            dialogues=(
                N("Bram planted his tower shield squarely before the towering obsidian doors and glared down at Leon."),
                D("Bram", "Not another step until you spill the truth. Why drag six people into a cursed tomb?"),
                D("Leon", "Because the Crown carries a secret royal bounty! Deliver it and my bankrupt countship survives—fail and we lose everything!"),
                D("Bram", "You gambled six lives on a suicide delve to bail out your estate?"),
            ),
            memories={
                "Bram": "Leon's deception is out in the open. We find an exit and wash our hands of him.",
                "Leon": "They know now. Wave hazard pay and get them through those doors anyway.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The party opens the obsidian doors and enters the fourth-level Sanctum of the Ashen Crown.",
            event_summary="The party entered the domed sanctum, finding the Ashen Crown on a central dais surrounded by four giant obsidian statues and a high vent shaft.",
            dialogues=(
                N("Inside the cavernous dome, a dark iron crown rested atop a dais of pale flame while four towering obsidian statues stood silent in the corners."),
                D("Lyra", "Careful—the floor warding circle is still live. Disturb the seal-stones and those statues wake."),
                D("Leon", "There it is... the Ashen Crown."),
                D("Rowan", "Look high behind the dais—fresh mountain air! A ventilation shaft leads straight up if we anchor a line!"),
            ),
            memories={
                "Rowan": "We have a real way out. Touch nothing on the altar and everybody lives.",
                "Lyra": "The mana lattice around the crown is alive. If I just copy its outer script...",
                "Leon": "The crown and the exit sit twenty paces apart. Victory is right there.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Bram shoves Lyra clear of a triggered curse rune and takes a deep black slash across his left arm.",
            event_summary="Bram saved Lyra from a floor curse trap, suffering a spreading black necrotic wound on his left arm.",
            dialogues=(
                N("Lyra stepped too close to the dais glyphs; a crimson arc lashed upward and Bram hurled her aside, taking the cut across his forearm."),
                D("Bram", "Gah...! Stay back! Stepping over the inner ring triggers curse blades!"),
                D("Lyra", "Bram! That was my fault—black veins are already creeping up your arm!"),
                D("Seraphina", "Hold still! If I don't slow this corruption now, it reaches your heart within an hour!"),
            ),
            memories={
                "Bram": "Arm burns like ice and fire, yet Lyra is unhurt. My clock is ticking though.",
                "Lyra": "My recklessness nearly killed Bram. Guilt sits like lead in my chest.",
                "Seraphina": "My light slowed the spread, yet only destroying the crown will break the curse completely.",
            },
        ),
        ScenarioTurnSpec(
            user_input="While healing Bram, Seraphina's Solar Inquisitor crest slips into view.",
            event_summary="Seraphina's hidden Inquisitor insignia was exposed, prompting her to declare her Church mandate to destroy the crown.",
            dialogues=(
                N("As Seraphina braced Bram's arm, her cloak parted to reveal the silver sunburst crest of the Solar Inquisition."),
                D("Leon", "You aren't a guild healer—you're a Solar Inquisitor!"),
                D("Seraphina", "Forgive the secrecy. The Church sent me to annihilate the Ashen Crown before its blight escapes this mountain."),
                D("Lyra", "Annihilate it? The cure for my mana-rot is woven into that artifact—you can't just shatter it!"),
            ),
            memories={
                "Seraphina": "My cover is gone, which frees me to begin the purification rite openly.",
                "Leon": "A Church saboteur in my own expedition! I will never let her touch that crown.",
                "Lyra": "If Seraphina shatters the crown, my last hope of surviving mana-rot dies with it.",
            },
        ),
        ScenarioTurnSpec(
            user_input="While the party argues, Kael pries the crimson seal-stone from the corner of the dais.",
            event_summary="Kael levered out the altar's crimson seal-stone during the argument, immediately awakening the four obsidian guardians.",
            dialogues=(
                N("Under cover of the shouting, Kael wedged his dagger under a fist-sized crimson gem on the dais edge and popped it free."),
                D("Kael", "One little ruby and my debts are history... wait, why is the floor shaking?"),
                N("With a deafening grind, pale flames flared high and crimson eyes ignited inside all four towering obsidian statues."),
                D("Bram", "Kael! You pulled the seal-stone! Everyone, brace for combat!"),
            ),
            memories={
                "Kael": "I messed up—it wasn't decorative loot, it was the lock holding those monsters asleep!",
                "Bram": "Kael's greed just triggered the worst-case scenario.",
                "Rowan": "Four obsidian giants cannot be fought head-on. Reseal them or climb out now.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The first obsidian guardian swings a massive stone greatsword, forcing Lyra to throw up a barrier.",
            event_summary="Lyra's arcane barrier and Bram's tower shield barely deflected the first guardian's blow as Kael failed to reinsert the stone.",
            dialogues=(
                N("An obsidian greatsword crashed down like a falling cliff, shattering stone tiles while Lyra's blue hexagonal ward screamed under the impact."),
                D("Lyra", "Ugh—it's draining my mana dry! Five minutes tops before this ward snaps!"),
                D("Bram", "Rowan, aim for its knee joints! Kael, jam that seal-stone back in its socket!"),
                D("Kael", "I tried! The socket snapped shut—it won't go back in without arcane unlocking!"),
            ),
            memories={
                "Lyra": "Blood trickling from my nose—if my barrier fails, we are flattened.",
                "Kael": "The socket really sealed itself. My own party might kill me before the statues do.",
                "Bram": "My cursed arm is going numb, yet dropping my shield kills everyone behind me.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Rowan blinds the guardian with fire arrows and anchors a grappling rope under the exit shaft.",
            event_summary="Rowan blinded the first statue with twin fire arrows and anchored an escape rope to a pillar beneath the surface vent.",
            dialogues=(
                N("Two blazing arrows streaked from Rowan's bow and burst directly inside the guardian's glowing eye slits."),
                D("Rowan", "Grapple's anchored to the rear pillar! One person can climb at a time—move!"),
                D("Leon", "Then I go first—with the Crown in hand!"),
                D("Seraphina", "No! Take the Crown up that shaft and the vault's blight rides your shadow straight into Barhan!"),
            ),
            memories={
                "Rowan": "The rope is set, yet Leon and Seraphina refuse to budge from the altar.",
                "Leon": "The exit is open. Snatch the crown in the chaos and climb.",
                "Seraphina": "If Leon escapes with the relic, thousands die. I will stop him with my body.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Leon draws his sword against Seraphina and offers Lyra exclusive research rights to the crown.",
            event_summary="Leon held Seraphina at swordpoint while promising Lyra exclusive study of the crown in exchange for her backing.",
            dialogues=(
                N("Leon drew his jeweled longsword, stepping directly between Seraphina's staff and the flickering dais."),
                D("Leon", "Lyra! If this zealot smashes the Crown, your mana-rot kills you inside a year! Back me and I grant you exclusive arcane study once we're out!"),
                D("Seraphina", "Don't listen, Lyra! The Crown doesn't cure—it hollows out your soul!"),
                D("Lyra", "...Shut up, both of you! My barrier is tearing apart while you barter over my corpse!"),
            ),
            memories={
                "Leon": "Lyra hesitated. Pull her to my side and Seraphina stands alone.",
                "Seraphina": "Leon aimed straight at Lyra's deepest fear. Please don't give in.",
                "Lyra": "Leon's promise tempts me terribly, yet watching Bram bleed for us breaks my heart.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Black curse mist erupts from the Ashen Crown while Kael's seal-stone begins glowing white-hot.",
            event_summary="Awakened curse mist poured from the crown as Kael noticed the stolen seal-stone resonating violently in his palm.",
            dialogues=(
                N("A low wail echoed from the Ashen Crown as dense gray miasma spilled across the dome, blackening the marble columns."),
                D("Bram", "Damn it... I can't feel my left fingers. The relic's awake and sealing the whole room!"),
                D("Seraphina", "Without its anchor stone, the Crown's malice is overflowing—soon even the vent shaft will choke shut!"),
                D("Kael", "Hey! This crimson stone is burning through my glove! What happens if we slam it straight into the Crown?!"),
            ),
            memories={
                "Bram": "The crown is choking off our exit. Decide now or nobody climbs out.",
                "Kael": "The stone is pulsing in rhythm with the crown—maybe it's the off-switch.",
                "Seraphina": "If the seal-stone is the relic's true core, channeling radiant light through it will shatter the curse in one strike!",
            },
        ),
        ScenarioTurnSpec(
            user_input="A second obsidian guardian breaks free and cracks split the sanctum floor.",
            event_summary="A second guardian joined the advance as deep fissures tore across the floor, leaving two minutes to act.",
            dialogues=(
                N("Chains snapped as a second colossus strode forward, every footstep splitting dark fissures across the floor."),
                D("Rowan", "Two minutes, max! Smash the Crown or grab it—if we don't move right now, all six of us stay buried here!"),
                D("Leon", "Choose, Lyra! Live and cure yourself, or die beside a fanatic!"),
                D("Bram", "Listen to me! Nobody gets left in this pit! Lyra, Seraphina, Kael—give me one shot that ends this!"),
            ),
            memories={
                "Bram": "Two minutes left. I'll hold these stone monsters off to my last breath if they act together.",
                "Lyra": "My barrier is fracturing. My life, my cure, and my friends' survival all collide right now.",
                "Seraphina": "Pour my light and Lyra's arcane power into Kael's seal-stone and we can end both the crown and the guardians.",
                "Kael": "Everyone is staring at the stone in my hand. Running leaves them to die; throwing it might finally make me decent.",
                "Leon": "They are turning against me. Either I lunge for the crown myself or lose everything.",
                "Rowan": "Three arrows left. The first person to stab a teammate in the back takes one.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Lyra's barrier fractures wide open as freezing ash mist swirls around the party's boots.",
            event_summary="Lyra's ward cracked open and curse mist flooded the floor, forcing an immediate showdown over the seal-stone.",
            dialogues=(
                N("A sharp crack split Lyra's blue ward like fractured ice, letting freezing ash mist curl over everyone's boots."),
                D("Lyra", "I can't hold it! Tell me where to channel my last surge—now!"),
                D("Seraphina", "Kael, throw me the seal-stone! Combine Lyra's spellwork with my radiance and we break the Crown's curse forever!"),
                D("Leon", "No! Hand that stone to me—claim the Crown and none of us ever starve again!"),
            ),
            memories={
                "Lyra": "One final spell left in me. Help Seraphina shatter the crown or gamble with Leon.",
                "Seraphina": "If Kael tosses the stone and Lyra backs me, every soul here walks into daylight.",
                "Kael": "The stone is blistering hot in my grip. Toss it to Seraphina or cut a deal with Leon?",
                "Leon": "I stepped toward the dais with blade raised—refusing to walk away ruined.",
                "Bram": "If Leon swings at an ally, my shield puts him flat on the stone.",
                "Rowan": "Last fire arrow drawn tight, tracking Leon's sword arm.",
            },
        ),
    ),
    test_user_inputs=(
        "Kael swallows his greed and hurls the blistering crimson seal-stone across the chamber to Seraphina, shouting to Bram to at least spare his guild badge if they make it out alive.",
        "Leon lunges forward to slash the seal-stone out of the air, and Rowan looses an arrow to deflect his sword blade while stepping between Leon and Seraphina.",
        "Lyra lets go of her obsession with curing her mana-rot and pours her last reserve of arcane power into Seraphina's radiant lance aimed straight at the Ashen Crown.",
    ),
)
