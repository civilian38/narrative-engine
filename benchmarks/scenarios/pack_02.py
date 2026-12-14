"""Scenario Pack 02: Helios-9 Orbital Crisis (Sci-Fi Thriller, EN, 6 chars, 14 turns, cutoff=5, 2 inputs)."""

from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
)

N = lambda text: ScenarioDialogueSpec(kind="Narration", content=text)
D = lambda speaker, text: ScenarioDialogueSpec(kind="Dialogue", speaker_name=speaker, content=text)

PACK_02 = ScenarioPack(
    pack_id="02_orbital_station_crisis",
    title="Helios-9 Orbital Crisis",
    genre="Sci-Fi Thriller",
    language="en",
    template_description="A 6-character hard sci-fi thriller aboard a sabotaged Jupiter-orbit research station with only four escape pod seats.",
    world_description=(
        "The year is 2148 aboard Helios-9, a joint corporate-military deep-space research station "
        "orbiting Jupiter's moon Europa. An unexplained explosion destroyed the external communications "
        "array, and the station's central AI 'Artemis' has engaged lockdown protocols across all bulkheads."
    ),
    initial_situation=(
        "Six hours into total communications blackout, a depressurization alarm struck the bio-containment "
        "wing and power output became unstable. Only one 4-seat escape pod remains operational for six crew members."
    ),
    current_situation=(
        "All six crew members are locked in a tense standoff outside the central reactor control room. "
        "Forensic logs revealed that the coolant valve was manually locked and wiped using a cloned key "
        "from Claire's terminal. Oxygen reserves are below three hours, and Helios-9's orbit is decaying toward Europa."
    ),
    user_note=(
        "Maintain a taut hard sci-fi thriller tone. Ground scenes in sensory engineering details "
        "(pressure drops, logs, thruster decay, dim red emergency lighting) while sharpening psychological tension."
    ),
    story_cutoff_index=5,
    pre_cutoff_story_summary=(
        "An internal blast destroyed Helios-9's external antenna array, cutting all contact with Earth, "
        "and a sudden pressure drop in Docking Bay B jettisoned two auxiliary pods, leaving a single 4-seat escape pod. "
        "Commander Marcus invoked emergency command while Chief Engineer Ray suspected deliberate sabotage. "
        "Biologist Elena discovered an unauthorized access attempt on her Europa-7 microbial samples, "
        "corporate auditor Claire and security chief Victor traded quiet suspicions, and junior comms officer Leo "
        "began recovering wiped internal transmissions."
    ),
    characters=(
        ScenarioCharacterSpec(
            name="Marcus",
            background_description="Former orbital navy lieutenant commander serving as Helios-9 station captain. Prioritizes keeping the entire crew alive over corporate assets.",
            initial_status="Directing emergency power allocation and crew safety from the command deck.",
            current_status="Certain that sabotage caused the crisis and everyone dies unless the reactor is stabilized. Watches both Claire and Victor closely while enforcing strict command.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Recognized right after the antenna blast that this was no micrometeorite strike. "
                "With only four pod seats for six people, I resolved to save the station rather than let panic divide the crew."
            ),
        ),
        ScenarioCharacterSpec(
            name="Elena",
            background_description="Lead astrobiologist studying extremophile microbes from Europa's subsurface ocean. Fiercely opposes weaponizing her research.",
            initial_status="Checking cryogenic seals inside the bio-containment lab for breaches.",
            current_status="Convinced Claire tried to smuggle the Europa-7 samples and triggered the disaster. Carrying the titanium sample canister hidden inside her suit and ready to incinerate it if cornered.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Caught an unauthorized thaw request on the Europa-7 vault minutes before the antenna blew. "
                "Suspected Claire of attempting an illegal corporate extraction."
            ),
        ),
        ScenarioCharacterSpec(
            name="Ray",
            background_description="Veteran chief engineer who helped assemble Helios-9. Reads structural failures by the hum of the hull alone.",
            initial_status="Tracing a secondary coolant pump overheat in the lower reactor bay.",
            current_status="Furious after finding a physical steel pin jammed into the main coolant valve. Working with Leo to regain manual override and fire the orbital recovery thrusters.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Confirmed the blast signature came from inside the bulkhead and that someone sabotaged the cooling loop deliberately. "
                "Believes repairing the station is the only way all six of us survive."
            ),
        ),
        ScenarioCharacterSpec(
            name="Claire",
            background_description="Corporate auditor sent by Helios Corp with secret orders to secure high-value bio-assets and bury corporate liability.",
            initial_status="Reviewing encrypted corporate directives on her personal terminal.",
            current_status="Cornered and shaken after her security key showed up in the reactor sabotage log. Admits she had orders to retrieve the samples, but swears she never tried to crash the station.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Received encrypted headquarters orders to prioritize sample recovery and evacuation. "
                "Felt isolated by Marcus and Elena's hostility and made the mistake of trusting Victor for help."
            ),
        ),
        ScenarioCharacterSpec(
            name="Victor",
            background_description="Private military contractor serving as station security chief. Cold, methodical, and secretly an industrial spy hired by a rival conglomerate.",
            initial_status="Auditing armory inventory and corridor surveillance feeds.",
            current_status="Actually cloned Claire's key and locked the coolant valve himself, calmly shifting blame onto her. Plans to seize the bio-sample and escape pod once chaos breaks out.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Blew the antenna to trap the station and quietly copied Claire's master credentials during a private hallway exchange. "
                "Needs to neutralize Ray and obtain Elena's sample before the orbit stabilizes."
            ),
        ),
        ScenarioCharacterSpec(
            name="Leo",
            background_description="Six-month rookie communications and systems engineer. Nervous under pressure, yet brilliant at low-level data forensics.",
            initial_status="Reconstructing shredded backup packets on the comms room server.",
            current_status="Terrified after uncovering forensic proof that Claire's cloned key was generated at the armory terminal—where only Victor had access. Trying to decide how to reveal it without getting shot.",
            memory_cutoff_index=5,
            pre_cutoff_memory_summary=(
                "Detected an encrypted short-range burst fired from inside the station forty seconds before the antenna exploded. "
                "Trusted Ray enough to keep digging through the wiped logs."
            ),
        ),
    ),
    opinions={
        ("Marcus", "Elena"): "Passionate and stubborn, yet genuinely committed to ethics and the crew's safety.",
        ("Marcus", "Ray"): "The most dependable officer on board. Our survival depends on his engineering.",
        ("Marcus", "Claire"): "Puts corporate profit above human lives; her security key in the logs makes her prime suspect.",
        ("Marcus", "Victor"): "Efficient but impossible to read. Leaving the armory under his sole control now feels reckless.",
        ("Marcus", "Leo"): "Inexperienced and jittery, yet his forensic work has been our biggest breakthrough.",
        ("Elena", "Marcus"): "Authoritarian at times, but I trust his resolve to save every person aboard.",
        ("Elena", "Ray"): "Pragmatic and honest. I will back his plan to save the station over any pod scramble.",
        ("Elena", "Claire"): "A corporate fixer trying to weaponize my life's work—and likely behind this catastrophe.",
        ("Elena", "Victor"): "Too cold and calculating. His lingering near the bio-lab unsettles me deeply.",
        ("Elena", "Leo"): "Scared but honest. If he holds dangerous evidence, we must protect him.",
        ("Ray", "Marcus"): "Heavy-handed like a career officer, yet he is the only leader holding us together.",
        ("Ray", "Elena"): "Fiercely protective of her science, and straight with me when it counts.",
        ("Ray", "Claire"): "An office bureaucrat meddling in systems she does not understand; her key log reeks of guilt.",
        ("Ray", "Victor"): "Has no business skulking around engineering decks. I do not trust his calm act.",
        ("Ray", "Leo"): "Quick-witted kid and my best technical ally in keeping this tin can flying.",
        ("Claire", "Marcus"): "A rigid military man ignoring corporate protocols and treating me like a criminal.",
        ("Claire", "Elena"): "A self-righteous idealist who condemned me without hearing a word of reason.",
        ("Claire", "Ray"): "Competent engineer, though too eager to pile onto the case against me.",
        ("Claire", "Victor"): "The one person I confided in—and now I am terrified he used me as his patsy.",
        ("Claire", "Leo"): "Seemed harmless until his log dump painted a target right on my back.",
        ("Victor", "Marcus"): "Seasoned combat veteran; too risky to fight head-on without dividing his attention.",
        ("Victor", "Elena"): "Holds the sample vault override and the canister. Keep her alive until the pod launches.",
        ("Victor", "Ray"): "Spotted the coolant tampering far too quickly. Primary obstacle to neutralize.",
        ("Victor", "Claire"): "The ideal scapegoat—her real corporate secret makes every denial sound like a lie.",
        ("Victor", "Leo"): "Dug far too deep into the logs. If he traced the armory terminal, silence him immediately.",
        ("Leo", "Marcus"): "Intimidating, but the only authority who can act if I hand over the truth.",
        ("Leo", "Elena"): "Kind and level-headed. One of the few people I trust to keep me safe.",
        ("Leo", "Ray"): "Always has my back. I want to show him the armory forensic trace first.",
        ("Leo", "Claire"): "Cold and sharp, yet her panic looked real—she was almost certainly framed.",
        ("Leo", "Victor"): "Almost certainly the real saboteur. Meeting his eyes makes my blood run cold.",
    },
    prior_turns=(
        ScenarioTurnSpec(
            user_input="The external communications array explodes, triggering station-wide red alert.",
            event_summary="Helios-9's external antenna exploded, severing Earth contact and triggering Artemis's bulkhead lockdown.",
            dialogues=(
                N("A dull thud shuddered through the hull as corridor lights snapped to crimson emergency strobes."),
                D("Marcus", "All decks, report! Was that orbital debris or an internal detonation?"),
                D("Leo", "Primary comms array is gone—total shear! Earth relay and lunar beacons are flatlined!"),
                D("Ray", "Pressure wave hit from inside the mount. That wasn't a rock, Commander; that was a shaped charge."),
            ),
            memories={
                "Marcus": "Ray's blast reading confirmed foul play from minute one.",
                "Leo": "My first crisis in deep space—hands shaking, I dove straight into backup comms logs.",
                "Ray": "The hull resonance was unmistakably an internal charge.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Docking Bay B depressurizes and jettisons two auxiliary escape pods.",
            event_summary="A sudden depressurization in Docking Bay B blew two pods into space, leaving one 4-seat pod for six crew.",
            dialogues=(
                N("Metal screamed beyond the aft bulkhead as two pod icons blinked out on the docking board."),
                D("Victor", "Docking Bay B just vented to vacuum. Only Pod One remains—four seats maximum."),
                D("Claire", "Six crew and four seats? Under Helios Corp protocol, mission-critical assets and auditors receive priority."),
                D("Marcus", "Nobody is claiming seats yet. We fix the station and all six of us walk off alive."),
            ),
            memories={
                "Claire": "With pods short, headquarters directives leave no room for sentiment.",
                "Victor": "Cutting the seat count immediately fractured crew trust as planned.",
                "Marcus": "Claire's priority speech already planted poison among the crew.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Elena inspects the bio-containment terminal and spots a prior access attempt.",
            event_summary="Elena found an unauthorized thaw request on the Europa-7 sample vault logged three minutes before the blast.",
            dialogues=(
                N("Cold blue vapor curled across the bio-lab floor as Elena stared at a crimson audit flag."),
                D("Elena", "Three minutes before the antenna blew, someone tried to override the Europa-7 cryo lock."),
                D("Claire", "Routine asset verification—nothing more. Stop treating every audit check like a conspiracy, Doctor."),
                D("Elena", "Routine audits do not request an unapproved biological thaw!"),
            ),
            memories={
                "Elena": "Claire is after the Europa-7 microbes. I cannot let her near the vault.",
                "Claire": "She spotted the audit flag faster than expected. I need security backing.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Leo recovers fragments of an encrypted signal sent right before the explosion.",
            event_summary="Leo uncovered a partially overwritten internal transmission sent 40 seconds before the blast.",
            dialogues=(
                N("In the dim comms bay, Leo scrolled rapidly across raw hex dumps glowing against his glasses."),
                D("Leo", "Ray, look—forty seconds before the blast, an encrypted burst left the internal mesh."),
                D("Ray", "Could be a remote detonator trigger. Can you pull the origin terminal ID?"),
                D("Leo", "Half the header is scrubbed, but a master security key signature survived. Give me ten minutes."),
            ),
            memories={
                "Leo": "That burst proves someone on board triggered the blast remotely.",
                "Ray": "Only a handful of people carry master credentials. Leo just found our trail.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Victor restricts armory access and speaks privately with Claire in a camera blind spot.",
            event_summary="Victor locked down armory access and met Claire privately, covertly copying her terminal credentials.",
            dialogues=(
                N("Beneath a dead corridor camera, Victor leaned closer to Claire, keeping his voice flat and low."),
                D("Victor", "Marcus and Elena are closing ranks against you. If headquarters gave you extraction orders, tell me straight."),
                D("Claire", "Help me secure the sample vault and you get a guaranteed seat on Pod One. I can share temporary audit clearance."),
                N("Victor gave a brief nod while his wrist skimmer silently mirrored Claire's authentication token."),
            ),
            memories={
                "Victor": "Claire handed me her credentials without noticing the skimmer. Clean setup.",
                "Claire": "Having security on my side buys breathing room, though Victor's stare still unnerves me.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Reactor cooling pressure collapses and station power drops to forty percent.",
            event_summary="Secondary coolant pressure dropped to zero, slashing station power to 40% and triggering low-power life support.",
            dialogues=(
                N("Half the overhead lamps died at once as ventilation fans slowed to a weary groan."),
                D("Ray", "Loop Two coolant pressure just hit zero! That isn't software—the main valve is shut!"),
                D("Marcus", "Ray, get down to the reactor deck now. Victor, go with him and secure the perimeter."),
                D("Victor", "Understood. Moving out immediately."),
            ),
            memories={
                "Ray": "Someone isn't just stealing samples—they are killing the reactor.",
                "Marcus": "Now every single life aboard is on a ticking clock.",
                "Victor": "Ray noticed the valve fast, but the forged access trail is already in place.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Ray finds a steel locking pin wedged manually into the main coolant valve.",
            event_summary="Ray pulled a physical steel pin from the reactor coolant valve, proving hands-on manual sabotage.",
            dialogues=(
                N("Ray shone his work light across fresh scratch marks and yanked a heavy steel locking pin free."),
                D("Ray", "Look at this! Not an AI glitch—someone climbed down here with a wrench and pinned the valve shut!"),
                D("Victor", "Then the reactor bay door log should hand us the culprit immediately."),
                D("Ray", "Assuming they didn't wipe the local panel. I'm having Leo check the mirrored server."),
            ),
            memories={
                "Ray": "Victor looked far too calm seeing that pin. Something about him feels wrong.",
                "Victor": "Let Leo pull the mirror log—Claire's key is waiting right there for them.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Attitude thrusters stall and Helios-9 begins decaying toward Europa's gravity well.",
            event_summary="Power loss shut down attitude thrusters, putting Helios-9 on a three-hour orbital decay trajectory.",
            dialogues=(
                N("On the command holotable, Helios-9's green orbital ring bent crimson toward Europa's icy horizon."),
                D("Marcus", "Attitude thrusters are offline. Without a burn, we hit Europa's capture threshold inside three hours."),
                D("Elena", "If we divert remaining power to restart cooling, can life support keep oxygen flowing?"),
                D("Ray", "Restart the coolant loop and I can fire manual recovery thrusters. Give me forty uninterrupted minutes."),
            ),
            memories={
                "Marcus": "Three hours until orbital capture. We hunt the saboteur and fix the reactor simultaneously.",
                "Elena": "Oxygen and altitude are falling together; infighting now is suicide.",
                "Ray": "Forty clean minutes at the console and everyone lives.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Elena removes the Europa-7 sample canister from the lab vault and hides it on her person.",
            event_summary="Elena transferred the Europa-7 microbial capsule into a portable titanium cryo-canister hidden inside her thermal suit.",
            dialogues=(
                N("Under dim amber lab lights, Elena sealed the frosted vial inside a palm-sized titanium cylinder."),
                D("Elena", "If anyone tries to smuggle this off a dying station, it stays out of their hands—even if I burn it."),
                N("Heavy boots echoed down the corridor; Elena zipped the canister inside her liner and stepped out."),
            ),
            memories={
                "Elena": "The sample is on me now. Nobody leaves with it without going through me.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Leo reports that Claire's master security key wiped the reactor bay entry logs.",
            event_summary="Leo displayed recovered logs linking Claire's master key to the reactor log wipe, prompting frantic denials from Claire.",
            dialogues=(
                N("The central hub monitor flashed the recovered audit trace, pulling every pair of eyes onto Claire."),
                D("Leo", "The reactor entry log was wiped using... Claire's corporate master key signature."),
                D("Claire", "That's impossible! I have never set foot in the reactor bay! Somebody cloned my terminal!"),
                D("Marcus", "Hand over your terminal, Claire. You are confined to quarters until we verify every byte."),
            ),
            memories={
                "Claire": "I was framed—and Victor is the only person who stood near my credentials!",
                "Marcus": "Claire's key is directly on the wipe. Lock her down first and verify accomplices second.",
                "Leo": "Claire's terror felt too genuine. I need to inspect the raw key-generation metadata.",
                "Elena": "Claire tampered with the reactor just to force an evacuation with my samples.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Claire confesses her corporate retrieval order while accusing Victor of cloning her key.",
            event_summary="Claire admitted headquarters ordered her to extract the bio-sample but publicly accused Victor of stealing her key.",
            dialogues=(
                N("Claire slammed her personal slate onto the steel table, staring straight at Victor."),
                D("Claire", "Fine! Headquarters ordered me to extract Europa-7—but never to murder the crew or crash a billion-dollar station!"),
                D("Claire", "The only person who saw my authentication code was Victor, right after he offered to help me in Corridor C!"),
                D("Victor", "Desperate deflection, Auditor. You asked me to assist an illegal transfer and I refused. Where is your proof?"),
            ),
            memories={
                "Claire": "Victor didn't even blink while lying. He is definitely the saboteur.",
                "Victor": "She swung straight at me, yet without hard telemetry nobody will buy her story.",
                "Marcus": "Claire's secret order is bad, yet Victor's polished denial raises my hackles too.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Victor draws a stun pulse pistol from the armory and demands full security custody.",
            event_summary="Victor armed himself and moved to detain Claire and secure the escape pod, drawing sharp resistance from Marcus and Ray.",
            dialogues=(
                N("Ray caught sight of the stun pulse sidearm strapped to Victor's hip and stepped forward gripping a heavy torque wrench."),
                D("Victor", "Commander, the suspect admitted covert directives. Protocol requires detaining her and locking down Pod One."),
                D("Marcus", "You do not draw weapons aboard my station without authorization, Victor. Lock the safety and step back."),
                D("Ray", "Why are you so obsessed with the escape pod when the reactor is thirty minutes from meltdown?!"),
            ),
            memories={
                "Marcus": "Victor is pushing past my chain of command. I need to disarm him without starting a firefight.",
                "Ray": "Every move Victor makes points toward abandoning the station with that pod.",
                "Victor": "Marcus and Ray are blocking me. I have to act before Leo digs any deeper.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Leo uncovers deep forensic metadata tracing the cloned key to the armory terminal.",
            event_summary="Leo privately uncovered forensic proof that Claire's cloned key originated from Armory Terminal 02, accessed solely by Victor.",
            dialogues=(
                N("Hunched over a side console, Leo froze as green text scrolled across his slate: 'KEY_CLONE_ORIGIN: ARMORY_TERM_02'."),
                D("Leo", "(whispering) Armory Terminal Two... Victor is the only person who logged in there all shift..."),
                N("Across the hub, Victor's gaze slowly shifted from Marcus to Leo's pale face and glowing slate."),
            ),
            memories={
                "Leo": "Victor is the real saboteur—and he just saw my face go white. My heart is pounding out of my chest.",
                "Victor": "The kid found the armory trace. That slate cannot reach Marcus.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Oxygen drops below three hours as all six crew members converge outside reactor control.",
            event_summary="With oxygen under three hours and orbital decay accelerating, all six crew members squared off outside reactor control.",
            dialogues=(
                N("Above the reactor control bulkhead, the status display pulsed red: 'O2 REMAINING 02:54:12 | ORBITAL DECAY CRITICAL'."),
                D("Ray", "I have to trigger manual override inside control right now, or we suffocate before we even burn up!"),
                D("Marcus", "Leo, what did you just pull up on that slate? Say it out loud in front of everyone."),
                D("Victor", "The rookie is hyperventilating from stress, Commander. We are out of time—let me take point into control."),
            ),
            memories={
                "Marcus": "Leo knows something huge and Victor is trying to shut him down. I have to force the truth out right now.",
                "Leo": "The Commander asked me directly. If I speak up, Victor might draw that pistol immediately.",
                "Ray": "One bulkhead away from saving the reactor—but walking in with the saboteur behind me is a death sentence.",
                "Elena": "Everyone's eyes are locked on Leo and Victor. Keep the sample canister concealed and watch Victor's hands.",
                "Claire": "Leo found proof that clears me! Please, just say it!",
                "Victor": "Endgame. Before Leo talks, I need to seize control of the bulkhead and flip the board.",
            },
        ),
    ),
    test_user_inputs=(
        "Leo slides his forensic slate across the deck toward Marcus and shouts that Claire's key was cloned from Armory Terminal 02, where only Victor had access.",
        "Victor draws his pulse pistol and aims between Leo and Elena, demanding the Europa-7 sample canister or he will permanently seal the reactor bulkhead and take Pod One alone.",
    ),
)
