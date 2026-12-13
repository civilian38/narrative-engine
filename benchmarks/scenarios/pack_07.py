"""Scenario Pack 07: Arcana Academy Seal Breach (Arcane Academy Fantasy, EN, 6 chars, 12 turns, cutoff=0, 3 inputs)."""

from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
)

N = lambda text: ScenarioDialogueSpec(kind="Narration", content=text)
D = lambda speaker, text: ScenarioDialogueSpec(kind="Dialogue", speaker_name=speaker, content=text)

PACK_07 = ScenarioPack(
    pack_id="07_academy_magic_tournament",
    title="Arcana Academy Seal Breach",
    genre="Arcane Academy Fantasy",
    language="en",
    template_description="A 6-character magical academy mystery where a century-old vault seal shatters mid-tournament (cutoff=0 full verbatim history).",
    world_description=(
        "Arcana Academy, a prestigious floating island conservatory of magic. During the finals of the annual "
        "Spring Arcane Tournament, a century-old seal inside the Restricted Vault beneath the stadium cracked open, "
        "awakening a mana-devouring entity called the Void Wolf and locking the entire island inside an emergency ward."
    ),
    initial_situation=(
        "A violent mana tremor halted the tournament finals and forced spectators into shelters. "
        "When investigators descended into the Restricted Vault, they discovered the seal-crystal had been deliberately shattered."
    ),
    current_situation=(
        "At the central altar of the Restricted Vault, the Void Wolf has half-manifested and is draining the academy's mana. "
        "Student Council President Evan was framed by a forged crest of his noble house, while alchemy club captain Kai and "
        "scholarship prodigy Noah uncovered proof that Vault Curator Professor Vera broke the seal herself to recover a lost soul. "
        "Two of the three restraining chains are failing as the students prepare a four-element counter-seal."
    ),
    user_note=(
        "Keep a crisp, energetic arcane academy fantasy tone. Balance clever spellcraft, rival-to-ally chemistry, "
        "noble-vs-commoner tension, and emotional stakes beneath the glowing vault ceiling."
    ),
    story_cutoff_index=0,
    pre_cutoff_story_summary=None,
    characters=(
        ScenarioCharacterSpec(
            name="Noah",
            background_description="Commoner scholarship prodigy with rare non-elemental mana control who can read the directional flow of other mages' spell circuits.",
            initial_status="First to sense an artificial spell-dismantling pulse beneath the tournament arena.",
            current_status="Proved the flame crest framing Evan was a fake and decoded the vault's phase-inversion resealing array. Ready to link mana with Evan to shut the breach.",
        ),
        ScenarioCharacterSpec(
            name="Evan",
            background_description="Proud heir of the noble Ignis flame-magic house and Student Council President. Sharp-tongued yet fiercely protective of his peers.",
            initial_status="Coordinating spectator evacuation and leading the vault inspection squad.",
            current_status="Stung by being framed with his family's crest, yet newly respectful of Noah for proving his innocence. Channeling peak flame magic for the joint resealing.",
        ),
        ScenarioCharacterSpec(
            name="Chloe",
            background_description="Top healer and barrier mage of the Water Sanctum faculty. Gentle in manner yet iron-willed whenever friends are in danger.",
            initial_status="Treating bruised spectators before descending to shield the investigation team.",
            current_status="Straining to keep her sacred water ward intact against the Void Wolf's drain while hoping to talk Professor Vera down without anyone getting hurt.",
        ),
        ScenarioCharacterSpec(
            name="Kai",
            background_description="Eccentric alchemy club president armed with mana-spectrum goggles and volatile flasks. Dislikes rules but spots physical clues instantly.",
            initial_status="Packing detection goggles and neutralizing flasks to inspect the vault.",
            current_status="Detected rare moon-silver catalyst residue on both the shattered seal-crystal and Professor Vera's sleeves. Holding his last reverse-catalyst flash bomb.",
        ),
        ScenarioCharacterSpec(
            name="Iris",
            background_description="Disciplinary Committee captain from the Spellblade faculty. Strictly principled, swift with a lightning-etched sword, and fiercely loyal.",
            initial_status="Securing the Restricted Vault gate with her spellblade drawn.",
            current_status="Shocked that a respected professor endangered the whole academy, yet unhesitatingly stepping forward with lightning runes charged to stop the Void Wolf.",
        ),
        ScenarioCharacterSpec(
            name="Vera",
            background_description="Senior Restricted Vault curator and seventh-circle archmage. Secretly shattered the seal believing she could pull her century-lost lover's soul from the Void Wolf's core.",
            initial_status="Guiding the students calmly downward while masking her true intent.",
            current_status="Unmasked after her sleep mist failed against Kai's antidote flask, and shaken as her control ring cracks while the Void Wolf runs wild. Still desperately blocking the altar core.",
        ),
    ),
    opinions={
        ("Noah", "Evan"): "An insufferable aristocrat on normal days, yet he would never endanger the academy—I'll clear his name.",
        ("Noah", "Chloe"): "Our lifeline in every crisis. I need to end this before her barrier drains her dry.",
        ("Noah", "Kai"): "Chaotic alchemist with razor-sharp instincts—my best partner for proving who broke the seal.",
        ("Noah", "Iris"): "Strict to a fault, yet her blade and integrity are rock-solid once she sees the facts.",
        ("Noah", "Vera"): "Trusted her as a gentle mentor until her staff's circuit habit matched the forged seal-breaker.",
        ("Evan", "Noah"): "Used to irritate me endlessly, yet he cleared my house's honor in seconds. I owe him real respect.",
        ("Evan", "Chloe"): "The steadiness holding our squad together. I will not let that monster touch her.",
        ("Evan", "Kai"): "Breaks every lab regulation on campus, yet his catalyst test just saved us all.",
        ("Evan", "Iris"): "Dependable disciplinary captain. Knowing she refused to doubt me meant more than I'll admit.",
        ("Evan", "Vera"): "A revered professor who framed my house and unleashed a catastrophe—unforgivable.",
        ("Chloe", "Noah"): "Clever and kind-hearted; always finds the hidden thread when everyone else panics.",
        ("Chloe", "Evan"): "Frosty outside, deeply caring toward students inside. I never believed he was guilty.",
        ("Chloe", "Kai"): "Loud and reckless, yet his alchemy flasks keep rescuing us at the worst moments.",
        ("Chloe", "Iris"): "Fierce, fair, and brave. I trust her completely to guard our frontline.",
        ("Chloe", "Vera"): "Hurts deeply to see a beloved teacher consumed by a century of grief.",
        ("Kai", "Noah"): "The only genius around here who actually listens to my readings. Dream team material.",
        ("Kai", "Evan"): "Stiff noble president, though watching him get framed made me root for him anyway.",
        ("Kai", "Chloe"): "Absolute saint of the squad. Definitely brewing her a top-grade mana tonic after this.",
        ("Kai", "Iris"): "Constantly raids my alchemy lab—still the best sword to have between me and a monster.",
        ("Kai", "Vera"): "Stole moon-silver catalyst and broke a forbidden seal. Caught red-handed!",
        ("Iris", "Noah"): "Bends campus rules too freely, yet his skill and honesty just earned my full trust.",
        ("Iris", "Evan"): "Proud to a fault, yet honor means everything to him. He would never betray Arcana.",
        ("Iris", "Chloe"): "Tireless healer and true friend. I will hold the line in front of her ward.",
        ("Iris", "Kai"): "A walking lab hazard who somehow delivered the most decisive clue of the night.",
        ("Iris", "Vera"): "Turning my blade toward a teacher pains me, yet protecting the students comes first.",
        ("Vera", "Noah"): "His circuit-reading gift is far too dangerous; I underestimated a commoner student.",
        ("Vera", "Evan"): "His noble flame sigil served as a convenient decoy to buy me time.",
        ("Vera", "Chloe"): "A gifted barrier mage, though grief has hardened me past pleading.",
        ("Vera", "Kai"): "Spotting moon-silver dust on my cuffs was infuriatingly sharp for an undergraduate.",
        ("Vera", "Iris"): "Brave spellblade, yet even she cannot stop a seventh-circle mage easily.",
    },
    prior_turns=(
        ScenarioTurnSpec(
            user_input="A massive mana tremor halts the Spring Tournament finals and seals the floating island.",
            event_summary="A mana eruption beneath the arena halted the finals and triggered Arcana Academy's island-wide containment dome.",
            dialogues=(
                N("Marble tiles split across the tournament stadium as a violet mana pillar surged skyward, snapping a golden lockdown dome over the island."),
                D("Evan", "Finals suspended! Prefects, escort all spectators into the dormitory shelters immediately!"),
                D("Noah", "Wait, Evan—that wasn't a natural surge! Someone is deliberately unweaving the vault seal below us!"),
                D("Vera", "Oh dear... If the Void Wolf breaks free from Vault One, it will drain the island's levitation core. Come quickly."),
            ),
            memories={
                "Noah": "The pulse felt structured—someone actively dismantled a ward down there.",
                "Evan": "With the Headmaster away, securing the vault falls on me.",
                "Vera": "The first fissure opened right on schedule. Keep the students close as cover.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Chloe, Kai, and Iris join Noah, Evan, and Vera at the melted iron gate of the Restricted Vault.",
            event_summary="All six reached the Restricted Vault gate, finding it unlocked despite the master key remaining untouched in the curator's office.",
            dialogues=(
                N("At the foot of the spiral stairs, the century-old warded iron gate hung open, its hinges glistening faintly."),
                D("Iris", "Strange—the master key is still sealed inside the archive office, yet the gate opened cleanly."),
                D("Kai", "My spectrum goggles show moon-silver catalyst dust on the lock. No undergraduate can requisition that stuff."),
                D("Chloe", "Stay inside my water ward, everyone. The air down here is pulling mana straight out of our lungs."),
            ),
            memories={
                "Iris": "An unlocked gate with an untouched key points to high-level faculty clearance.",
                "Kai": "Moon-silver catalyst only comes from senior faculty stores.",
                "Chloe": "The Void Wolf's drain is already intense. I must pace my mana carefully.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The group discovers the shattered seal-crystal ringed by the flame crest of Evan's noble house.",
            event_summary="A burned Ignis family flame sigil was found around the shattered seal-crystal, casting immediate suspicion on Evan.",
            dialogues=(
                N("Shards of luminous quartz littered the floor around a scorched crimson sigil burned deep into the flagstones."),
                D("Iris", "That pattern... the Crimson Unbinding Crest of House Ignis! Evan, what is your family sigil doing here?!"),
                D("Evan", "Absurd! I was standing on the arena stage with three hundred witnesses! I never etched this!"),
                D("Vera", "Evan... did your father send you down here on some secret errand? How terribly disappointing..."),
            ),
            memories={
                "Evan": "Someone forged my house's signature spell specifically to frame me!",
                "Iris": "I cannot believe Evan did this, yet the burned sigil looks unmistakable.",
                "Vera": "Suspicion landed neatly on Evan. Now press onward to the altar core.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Noah kneels to trace the scorched flame sigil and proves it is a reverse-drawn forgery.",
            event_summary="Noah analyzed the sigil's mana flow and proved it was an imitation drawn inward-out rather than genuine House Ignis magic.",
            dialogues=(
                N("Noah pressed his bare palm over the scorched stone, sending pale neutral mana racing along the lines."),
                D("Noah", "It's a fake. Real Ignis flame arrays radiate outward from the core; this one was copied from the outside in."),
                D("Evan", "...You're clearing my name, Noah?"),
                D("Noah", "I hate rigged fights. Whoever copied your crest knows high-circle arcane theory—and left their own casting knot at the rim."),
            ),
            memories={
                "Noah": "That finishing knot looked eerily identical to the light spell Professor Vera cast on the stairs.",
                "Evan": "Noah saw through the forgery in seconds. I misjudged him completely.",
                "Vera": "That boy reads casting habits down to the knot. Keep an eye on him.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The half-manifested Void Wolf lunges from the rift with shadowy tendrils.",
            event_summary="The Void Wolf manifested at the vault altar and lashed out, forcing Iris, Chloe, and Evan into defensive combat.",
            dialogues=(
                N("A colossal wolf of billowing black smoke and twin crimson eyes tore half-free from the altar rift, turning nearby bookshelves to gray dust."),
                D("Iris", "Back up! My spellblade can sever the tendrils—Chloe, hold the shield!"),
                D("Chloe", "Sanctum Veil, stand firm! ...Ngh, it's drinking my barrier!"),
                D("Evan", "I'll draw its eyes with flame! Noah, can you read how to close the altar array?"),
            ),
            memories={
                "Iris": "Every clash drains mana off my blade. We cannot drag this fight out.",
                "Chloe": "Holding the barrier takes everything I have left.",
                "Evan": "Drawing aggro so Noah gets time to read the resealing script.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Kai's spectrum goggles spot identical moon-silver catalyst glowing on Professor Vera's sleeves.",
            event_summary="Kai quietly alerted Noah that the moon-silver catalyst from the broken seal matched glowing residue on Vera's cuffs and staff.",
            dialogues=(
                N("Dialing up his goggles, Kai saw matching lime-green luminescence on the quartz shards and along Vera's dark sleeve hems."),
                D("Kai", "(muttering to Noah) Bingo—exact same moon-silver catalyst coating Professor Vera's cuffs and staff."),
                D("Noah", "(quietly) Thought so. Her casting knot matched the forged Ignis crest too."),
                D("Kai", "Careful, man—she's a seventh-circle archmage. Call her out unprepared and we all hit the floor."),
            ),
            memories={
                "Kai": "Hard proof! Vera broke the seal, yet we need timing to beat an archmage.",
                "Noah": "Kai's scan sealed it. I need a counter-array ready before we confront her.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Professor Vera urges Evan and Iris to channel raw mana into the outer pillars under false pretenses.",
            event_summary="Vera instructed Evan and Iris to pour mana into the outer pillars, which Evan suspected would widen the breach instead.",
            dialogues=(
                N("Raising her crystal staff, Vera spoke smoothly while a feverish gleam flickered behind her calm eyes."),
                D("Vera", "Evan, Iris—pour raw mana into the flanking pillars while I stabilize the center!"),
                D("Evan", "Wait, Professor—feeding direct elemental mana into a fractured ward widens the rift!"),
                D("Vera", "Ancient bindings work in inverse phase, dear boy. Trust your instructor and channel now."),
            ),
            memories={
                "Evan": "Every theory textbook contradicts her order. Something is deeply wrong with Vera.",
                "Vera": "Evan knows too much theory. Hurry before the beast slips my control ring!",
            },
        ),
        ScenarioTurnSpec(
            user_input="Noah decodes the genuine phase-inversion resealing formula etched around the altar rim.",
            event_summary="Noah revealed that the flanking pillars required phase-inverted neutral mana to close the seal, exposing Vera's deception.",
            dialogues=(
                N("Noah's eyes snapped wide as he matched the rim runes against the swirling pulse inside the Void Wolf's chest."),
                D("Noah", "I've got it! Pouring raw flame or water straight in breaks the lock—you have to invert the phase with neutral mana at the center to slam it shut!"),
                D("Chloe", "Then... Professor Vera's instructions would have finished releasing it?"),
                D("Vera", "...Such a bright mind, Noah. A pity brilliance always meddles where it shouldn't."),
            ),
            memories={
                "Noah": "The true reseal works—and Vera just dropped her polite mask.",
                "Chloe": "Hearing Professor Vera admit it breaks my heart.",
                "Vera": "No more pretending. Put the children to sleep and claim the soul core myself.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Professor Vera unleashes a seventh-circle sleep mist, which Kai counters with an antidote blast.",
            event_summary="Vera cast wide-area slumber mist to incapacitate the students, but Kai's purifying alchemy flask dispersed the spell.",
            dialogues=(
                N("Violet slumber vapor erupted from Vera's staff, rolling across the chamber floor like a silent tide."),
                D("Vera", "Sleep gently, children. Once I pull his soul back from a century of darkness, I will lock the beast away myself!"),
                D("Kai", "Brought a purifying wind-salt bomb just in case! Hold your breath!"),
                N("A silver flask burst mid-air, whipping a crisp gale that shredded the violet mist before anyone fell."),
            ),
            memories={
                "Vera": "An undergraduate's alchemy just broke a seventh-circle spell!",
                "Kai": "My custom wind-salt bomb actually beat an archmage! Best lab project ever!",
                "Iris": "She put hundreds of students at risk for a personal obsession. No holding back now.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The Void Wolf snaps one of its three golden chains and defies Vera's control ring.",
            event_summary="The Void Wolf shattered its first restraining chain and broke loose from Vera's control ring, endangering even her.",
            dialogues=(
                N("With a bone-rattling howl, the Void Wolf wrenched its foreleg free, exploding one golden chain into glowing sparks."),
                D("Vera", "No! My control ring is cracking—stay down, give him back to me!"),
                D("Evan", "Wake up, Professor! That creature isn't holding a soul—it's going to swallow the whole island!"),
                D("Iris", "Noah! Give the order—how do we run your resealing array right now?!"),
            ),
            memories={
                "Vera": "A hundred years of study and my control ring is failing—could I have been wrong?",
                "Evan": "Forget punishing Vera for now; stop that beast before the island falls.",
                "Iris": "Waiting on Noah's exact signal to strike.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Noah lays out a coordinated four-pillar resealing plan linking his mana with Evan's.",
            event_summary="Noah assigned each student a pillar role and asked Evan to share the mana load for the central phase inversion.",
            dialogues=(
                N("Dust rained from the vault ceiling as Noah pointed rapidly between the four rune pillars and the center stone."),
                D("Noah", "Evan's flame and Chloe's water charge the side pillars, Iris pins its forelegs, Kai ignites the conduit dust—and I invert the center!"),
                D("Chloe", "Noah, inverting a century-old rift alone will shred your mana circuits!"),
                D("Noah", "Alone, yeah. Split the current with Evan and we survive it. Ready to trust a commoner, President?"),
            ),
            memories={
                "Noah": "Putting my life in Evan's hands—there is no other way to seal this.",
                "Evan": "Noah trusted me with the hardest part. House Ignis won't falter.",
                "Chloe": "Every piece aligned. I'll pour everything left into the water pillar.",
            },
        ),
        ScenarioTurnSpec(
            user_input="With a second chain cracking, a tearful Professor Vera steps in front of the altar core.",
            event_summary="As the second chain fractured, a desperate Vera blocked the central altar, forcing a final confrontation.",
            dialogues=(
                N("Deep fractures split the second golden chain while tears tracked down Vera's pale cheeks as she raised her staff before the core."),
                D("Vera", "Please—just thirty seconds more! Seal it now and he vanishes into nothing forever!"),
                D("Iris", "Professor, step aside! Hundreds of students above us will fall with this island if that chain snaps!"),
                D("Evan", "Noah, Kai, Chloe—positions! Restrain the professor without hurting her and close that rift!"),
            ),
            memories={
                "Vera": "Their resolve shakes me, yet letting go feels like losing him a second time.",
                "Noah": "I feel for her grief, yet the whole academy is hanging by one chain.",
                "Evan": "Flame mana surging at peak output—waiting on Noah's count.",
                "Chloe": "Readying both healing water and a ward to pull Vera out of harm's way.",
                "Kai": "Reverse-catalyst flash flask primed in my right hand.",
                "Iris": "Lightning runes crackling along my spellblade—ready to charge.",
            },
        ),
    ),
    test_user_inputs=(
        "Chloe calls out gently to Professor Vera, reciting the passage from the century-old Vault Chronicle proving her lover's soul passed peacefully long ago and the Void Wolf only mimics lingering memories to lure mages in.",
        "The second golden chain shatters and the Void Wolf lunges straight at a stunned Vera; Iris flashes forward with her lightning spellblade to intercept its jaws while Kai detonates his reverse-catalyst flash bomb.",
        "Noah and Evan clasp hands at the central altar to weave neutral and flame mana into the phase-inversion seal, giving a shaken Vera one last chance to lower her staff and add her seventh-circle power to lock the beast away.",
    ),
)
