"""Scenario Pack 10: The Corvus Arc Peace Accord (Space Opera Political Thriller, EN, 7 chars, 16 turns, cutoff=6, 4 inputs)."""

from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
)

N = lambda text: ScenarioDialogueSpec(kind="Narration", content=text)
D = lambda speaker, text: ScenarioDialogueSpec(kind="Dialogue", speaker_name=speaker, content=text)

PACK_10 = ScenarioPack(
    pack_id="10_interstellar_diplomacy",
    title="The Corvus Arc Peace Accord",
    genre="Space Opera Political Thriller",
    language="en",
    template_description="A 7-character, 16-turn space opera political thriller involving an assassination plot and covert arms cabal moments before a galactic peace treaty.",
    world_description=(
        "Corvus Arc, a neutral orbital parliament city hanging above a frontier star system. "
        "Two hours remain before the Earth Federation, the Valkyria Empire, and the Free Star Alliance sign "
        "a historic accord ending a decade-long interstellar war—until a covert assassination plot locks down the summit."
    ),
    initial_situation=(
        "On the morning of the treaty signing, untraceable nano-toxin was detected in the Imperial ambassador's "
        "breakfast goblet. With the diplomatic wing sealed, failure to sign by noon triggers three-fleet total war."
    ),
    current_situation=(
        "All seven players are locked in a razor-edged standoff inside the main chamber's antechamber with fifteen minutes to opening. "
        "Intelligence agent Cassandra and journalist Sera exposed the real conspiracy—a cross-border defense cabal called the Iron Balance—"
        "while Imperial Admiral Marcus holds a dead-man's EMP detonator wired beneath the hall as his own guards begin wavering."
    ),
    user_note=(
        "Write with sweeping, taut space-opera political thriller polish. Balance sharp diplomatic rhetoric, "
        "covert tradecraft, looming orbital fleet pressure, and high-stakes personal loyalties."
    ),
    story_cutoff_index=6,
    # Calibrated from real Gemma-4-E4B token measurements (n_ctx=32768) so both
    # story summary and character memory summary trigger cleanly on this English pack.
    story_summary_trigger_ratio=0.27,
    story_summary_target_ratio=0.23,
    memory_summary_trigger_ratio=0.18,
    memory_summary_target_ratio=0.16,
    pre_cutoff_story_summary=(
        "Trace nano-toxin discovered in Valkyria Ambassador Valeria's goblet triggered a quiet Level-1 lockdown of Corvus Arc "
        "two hours before the three-way peace accord. Federation Envoy Elena enlisted neutral Security Director Orion to investigate, "
        "while Imperial Admiral Marcus blamed the Free Star Alliance and moved Imperial cruisers into combat posture overhead. "
        "Alliance delegate Ryan fought to prove his faction's innocence alongside Federation operative Cassandra and investigative reporter Sera, "
        "uncovering dual Federation-Imperial military signatures on the poison and a bribed insider inside Orion's own security force."
    ),
    characters=(
        ScenarioCharacterSpec(
            name="Elena",
            background_description="Chief diplomatic envoy of the Earth Federation. Lost her family in the early war years and refuses to let ten years of bloodshed resume.",
            initial_status="Mediating frantically between Imperial and Alliance delegations to keep the treaty alive.",
            current_status="Staggered to learn Federation defense hawks helped fund the assassination plot, yet determined to expose them openly and sign the accord anyway.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Barely talked Marcus down from orbital intervention right after the poison scare. "
                "Authorized Cassandra to investigate even Federation officials without immunity."
            ),
        ),
        ScenarioCharacterSpec(
            name="Valeria",
            background_description="Direct Imperial ambassador for the Valkyria throne. Steel-nerved realist representing the Emperor's peace faction against hawkish admirals.",
            initial_status="Preserving icy diplomatic poise moments after surviving a poison attempt.",
            current_status="Ready to use her Imperial override cipher to strip Marcus of fleet command live on broadcast and march straight into the signing hall.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Survived the breakfast poisoning and immediately noticed how eagerly Marcus pointed at the Free Alliance. "
                "Suspected an internal Imperial coup long before the proof arrived."
            ),
        ),
        ScenarioCharacterSpec(
            name="Marcus",
            background_description="Supreme fleet commander of the Valkyria Empire. Believes peace surrenders Imperial hegemony and allied secretly with the cross-faction arms cabal Iron Balance.",
            initial_status="Holding three Imperial battlecruisers on orbital standby above Corvus Arc.",
            current_status="Cornered after his bribed security mole confessed and his guards saw the embezzled veterans' fund ledger. Finger poised over a wrist dead-man's EMP detonator.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Conspired with the Iron Balance to frame the Free Alliance via Valeria's staged assassination. "
                "Cassandra and Orion unraveled the trail far faster than promised."
            ),
        ),
        ScenarioCharacterSpec(
            name="Ryan",
            background_description="Young chief negotiator for the Free Star Alliance. Fighting to secure frontier colony independence and fair trade routes.",
            initial_status="Scrambling to clear the Free Alliance of false assassination charges before Imperial cruisers fire.",
            current_status="Vindicated by Cassandra and Sera's evidence and standing shoulder-to-shoulder with Elena and Valeria to shield them as the final takedown begins.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Recognized Marcus's accusation as a manufactured pretext for orbital bombardment. "
                "Passed early Iron Balance leads to Sera to break the information blockade."
            ),
        ),
        ScenarioCharacterSpec(
            name="Cassandra",
            background_description="Veteran Earth Federation intelligence operative posing as a diplomatic aide. Expert in signals forensics, counter-assassination, and close-quarters neutralization.",
            initial_status="Monitoring encrypted summit comms and kitchen access records from the shadows.",
            current_status="Thumb resting over a ten-second localized jamming burst that will freeze Marcus's EMP trigger long enough for Orion's bomb squad to sever the charge below.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Traced the nano-toxin to a black-budget Federation defense lab unlocked by an Imperial fleet cipher—proving a cross-border war-profiteering plot."
            ),
        ),
        ScenarioCharacterSpec(
            name="Orion",
            background_description="Security Director of neutral Corvus Arc. Fiercely non-aligned guardian of parliamentary law who takes internal betrayal personally.",
            initial_status="Enforcing Level-1 diplomatic containment while sweeping all three delegations.",
            current_status="Captured his bribed subordinate beneath the hall and ringed Marcus with tactical officers. Waiting for the jamming cue to disarm Marcus in one clean strike.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Discovered one of my own shift captains erased four minutes of kitchen security feeds for Marcus's aide. "
                "Swore to restore Corvus Arc's neutrality before the bells ring."
            ),
        ),
        ScenarioCharacterSpec(
            name="Sera",
            background_description="Independent galactic investigative journalist famed for exposing defense-contractor corruption across all three powers.",
            initial_status="Probing behind press barriers the moment the quiet lockdown snapped shut.",
            current_status="Hovering a live-relay micro-drone aimed at Marcus's wrist detonator and the Iron Balance ledgers, one tap away from broadcasting to eighty billion citizens.",
            memory_cutoff_index=6,
            pre_cutoff_memory_summary=(
                "Followed Ryan's tip and linked Iron Balance shell accounts straight to both Imperial and Federation war hawks."
            ),
        ),
    ),
    opinions={
        ("Elena", "Valeria"): "An adversary by flag, yet a courageous partner who truly wants this war ended.",
        ("Elena", "Marcus"): "A warlord willing to murder his own ambassador to keep his battlecruisers firing.",
        ("Elena", "Ryan"): "Blunt and impatient, yet his honesty and courage under fire won my deep respect.",
        ("Elena", "Cassandra"): "The sharpest operative I have ever trusted with the fate of a treaty.",
        ("Elena", "Orion"): "Unshakably principled. Once the proof landed, he didn't hesitate for a second.",
        ("Elena", "Sera"): "Impossible to manage, yet her live broadcast is our strongest shield against war.",
        ("Valeria", "Elena"): "No naive dreamer—a steel-spined diplomat worthy of signing history beside.",
        ("Valeria", "Marcus"): "A traitor who sold fallen Imperial soldiers' honor to weapons merchants.",
        ("Valeria", "Ryan"): "Kept his head while framed for murder; the Alliance chose its envoy well.",
        ("Valeria", "Cassandra"): "Federation spy or not, she saved my life and exposed the real conspiracy.",
        ("Valeria", "Orion"): "The last truly neutral lawman in the sector. I back his arrest warrant completely.",
        ("Valeria", "Sera"): "Airing Imperial dirty laundry stings, yet exposing Marcus publicly is the only clean cut.",
        ("Marcus", "Elena"): "A soft diplomat who will be buried politically the moment this summit collapses.",
        ("Marcus", "Valeria"): "Giving away Imperial supremacy with a pen stroke—she cannot be allowed to sign.",
        ("Marcus", "Ryan"): "A frontier upstart whose faction was supposed to take the blame cleanly.",
        ("Marcus", "Cassandra"): "The Federation ghost who tore my entire operation apart in under an hour.",
        ("Marcus", "Orion"): "A stubborn neutral bureaucrat whose own staff I nearly bought out from under him.",
        ("Marcus", "Sera"): "One tap on her broadcast rig turns my own fleet officers against me.",
        ("Ryan", "Elena"): "The first major-power envoy who actually treats frontier worlds as equals.",
        ("Ryan", "Valeria"): "Icy yet honorable. Remove Marcus and she will keep her Imperial word.",
        ("Ryan", "Marcus"): "A war profiteer eager to burn frontier colonies to keep defense budgets flowing.",
        ("Ryan", "Cassandra"): "Cleared our name and caught the real killers—I owe her my life.",
        ("Ryan", "Orion"): "Fair to the bone. Rough on us at first, now standing right beside us.",
        ("Ryan", "Sera"): "Fearless reporter willing to face armed guards so the galaxy sees the truth.",
        ("Cassandra", "Elena"): "A rare leader worth bleeding for. She is walking into that signing hall alive.",
        ("Cassandra", "Valeria"): "Nerves of pure titanium. Primary target for any backup assassin, so stay close.",
        ("Cassandra", "Marcus"): "Desperate enough to level the whole chamber rather than face court-martial.",
        ("Cassandra", "Ryan"): "Fast instincts and real grit—easy to fight alongside when things go hot.",
        ("Cassandra", "Orion"): "Reliable commander, though his force's breach means we finish this ourselves.",
        ("Cassandra", "Sera"): "Recklessly bold, yet putting those ledgers on-screen just cracked Marcus's guards.",
        ("Orion", "Elena"): "Respects parliamentary neutrality even under extreme crisis.",
        ("Orion", "Valeria"): "Stood firm under assassination threat; she deserves our full protection.",
        ("Orion", "Marcus"): "Bribed my officer and planted a bomb under neutral ground. Immunity ends today.",
        ("Orion", "Ryan"): "Owe him an apology for suspecting the Alliance; his poise helped expose the plot.",
        ("Orion", "Cassandra"): "Broke half a dozen covert rules, yet saved Corvus Arc from turning to ash.",
        ("Orion", "Sera"): "Slipped past three press cordons—still, I won't stop her lens from rolling now.",
        ("Sera", "Elena"): "Refused to bury her own side's corruption. Rare integrity in galactic politics.",
        ("Sera", "Valeria"): "Commanding presence; her live dismissal of Marcus will echo across every system.",
        ("Sera", "Marcus"): "The smiling face of ten years of profitable slaughter—about to fall live on air.",
        ("Sera", "Ryan"): "Gave me the opening thread that cracked the Iron Balance wide open.",
        ("Sera", "Cassandra"): "Cool-headed ghost who fed me the exact ledger keys when it counted.",
        ("Sera", "Orion"): "By-the-book director who actually enforces the book on admirals too.",
    },
    prior_turns=(
        ScenarioTurnSpec(
            user_input="Trace nano-toxin is detected in Ambassador Valeria's breakfast goblet, locking down the summit.",
            event_summary="Nano-toxin was detected in Valeria's goblet; Orion locked down the wing while Marcus blamed the Free Alliance.",
            dialogues=(
                N("A diagnostic scanner chimed scarlet above a crystal goblet of blue wine: 'UNREGISTERED NANO-NEUROTOXIN'."),
                D("Orion", "Level-1 diplomatic containment is now active. No delegation leaves this deck until we find the source."),
                D("Marcus", "A brazen assassination attempt on our ambassador! The Free Alliance is trying to sabotage the accord!"),
                D("Ryan", "Spare us the theater, Admiral! Peace is the only thing keeping our colonies from Imperial bombardment!"),
            ),
            memories={
                "Valeria": "Marcus blamed the Alliance before the scan even finished. Far too rehearsed.",
                "Orion": "Poison passed through parliamentary screening. Someone on my roster helped.",
                "Ryan": "An obvious false flag designed to restart the war.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Admiral Marcus orders Imperial battlecruisers into combat posture above Corvus Arc.",
            event_summary="Marcus moved three Imperial cruisers to weapon-ready orbit, drawing sharp pushback from Elena and Valeria.",
            dialogues=(
                N("Beyond the panoramic viewport, three towering Valkyria battlecruisers angled their broadside batteries toward the station."),
                D("Elena", "Admiral Marcus! Deploying offensive posture over neutral Corvus Arc violates the armistice—stand down!"),
                D("Marcus", "Give me the assassin within two hours, Envoy, or Imperial cruisers secure our delegation directly."),
                D("Valeria", "By Imperial decree, Admiral, authority over this delegation rests with me—not your gunnery deck."),
            ),
            memories={
                "Elena": "Marcus wants a pretext to fire. Two hours to expose the truth.",
                "Valeria": "Marcus openly bypassed my authority. He intends to wreck this treaty.",
                "Marcus": "Orbital guns overhead will keep every delegate sweating until noon.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Elena secretly authorizes Cassandra to investigate Federation officials alongside Imperial suspects.",
            event_summary="Elena granted Cassandra unrestricted covert clearance to trace the nano-toxin's origin regardless of faction.",
            dialogues=(
                N("Behind a privacy acoustic field, Elena slipped a black authorization chip into Cassandra's palm."),
                D("Elena", "That toxin is beyond frontier tech, Cassandra. Trace it through Imperial command or Federation defense—spare no one."),
                D("Cassandra", "Already pulled a mirror of the toxicology scan. Give me twenty minutes to crack the molecular signature."),
                D("Elena", "Even if it implicates my own senate, bring me the truth."),
            ),
            memories={
                "Cassandra": "Elena's integrity makes this mission worth every risk.",
                "Elena": "Only Cassandra can slice through three intelligence agencies in two hours.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Ryan slips investigative reporter Sera early files on the defense cabal Iron Balance.",
            event_summary="Ryan handed Sera leaked arms-deal records pointing to a cross-faction profiteering cabal called the Iron Balance.",
            dialogues=(
                N("In the press service stairwell, Ryan pressed a thumbnail-sized data cube into Sera's hand."),
                D("Ryan", "We're being framed, Sera. Inside that cube are shell records for 'Iron Balance'—Federation and Imperial contractors splitting war profits."),
                D("Sera", "Enemy defense cartels colluding to stretch out a ten-year war? Tie that to the poison and you end their game."),
                D("Ryan", "Don't let them bury this behind diplomatic silence."),
            ),
            memories={
                "Sera": "A cross-border war cartel—the story of the century if we prove the link.",
                "Ryan": "Backroom diplomacy won't stop Marcus's guns; public exposure will.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Cassandra matches the nano-toxin to a Federation black-budget lab and an Imperial fleet cipher.",
            event_summary="Cassandra proved the toxin combined a Federation contractor compound with an Imperial command activation key.",
            dialogues=(
                N("Cassandra projected a dual-helix molecular overlay onto Orion's conference table."),
                D("Cassandra", "Compound manufactured by Federation contractor Titan Labs, armed via an encrypted Valkyria Fleet Command cipher."),
                D("Orion", "Federation hardware paired with Imperial launch keys... Neither single faction—a joint hawk conspiracy."),
                D("Elena", "Then the Free Alliance is cleared. Now find who carried it past parliament security."),
            ),
            memories={
                "Cassandra": "Hard forensic proof of cross-faction collusion. Next step: the insider.",
                "Orion": "Time to sweep my own security logs line by line.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Orion uncovers four erased minutes of kitchen surveillance deleted by his own shift captain.",
            event_summary="Orion caught shift captain Keller erasing four minutes of video showing Marcus's aide entering the kitchen, and learned Keller went to the power deck.",
            dialogues=(
                N("In the security hub, Orion forced a raw cache restore across a four-minute gap in the kitchen feed."),
                D("Orion", "My own shift captain, Keller, blanked four minutes at 07:12—just long enough for Marcus's aide to slip inside."),
                D("Cassandra", "Grab Keller quietly and we learn their backup plan."),
                D("Orion", "Keller signed into the power sub-deck beneath the main chamber ten minutes ago. That means a second strike!"),
            ),
            memories={
                "Orion": "One of my own officers sold out Corvus Arc. I will arrest him personally.",
                "Cassandra": "First plot failed, so they planted something directly under the signing hall!",
            },
        ),
        ScenarioTurnSpec(
            user_input="Sera links Iron Balance shell accounts directly to Marcus's staff and a Federation defense senator.",
            event_summary="Sera cross-matched Iron Balance shell transfers to both Marcus's office and the Federation Defense Committee chair.",
            dialogues=(
                N("Meeting Cassandra in an alcove, Sera layered financial flow diagrams over the lab serial codes."),
                D("Sera", "Locked it in! Titan Labs slush funds routed through three ghost accounts straight to Marcus's deputy and the Federation Defense Chair."),
                D("Cassandra", "Queue it on the parliamentary uplink, but hold transmission until Elena and Valeria give the word."),
                D("Sera", "Uplink's live and waiting. One tap hits eighty billion viewers."),
            ),
            memories={
                "Sera": "Every trail connects cleanly. One button shatters their immunity.",
                "Cassandra": "Public leverage is primed; now neutralize whatever Keller planted below.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Valeria meets privately with Elena and Ryan to pledge they will sign the accord regardless of threats.",
            event_summary="Elena, Valeria, and Ryan forged a private pact to open the signing chamber on schedule as soon as the secondary threat is cleared.",
            dialogues=(
                N("With all aides dismissed, the three chief delegates sat around a small round table."),
                D("Valeria", "Marcus's hand in the poisoning is clear. Imperial hawks are defying the throne to keep this war burning."),
                D("Ryan", "Then the three of us walk into that hall and sign in front of the whole galaxy before they can stage another incident."),
                D("Elena", "Agreed. The moment Orion and Cassandra clear the lower deck, we open the doors on time."),
            ),
            memories={
                "Valeria": "Strange to feel deeper solidarity with former enemies than my own admiral.",
                "Elena": "All three delegations stand united now.",
                "Ryan": "The Alliance is back at the table as an equal partner.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Orion and Cassandra subdue Keller beneath the hall and discover a remote EMP bomb.",
            event_summary="Orion and Cassandra arrested Keller beside a dual EMP-thermal bomb wired to a dead-man's trigger on Marcus's wrist.",
            dialogues=(
                N("In the dim power conduit below the hall, Cassandra pinned Keller while Orion scanned a matte-black cylinder bolted to the main bus."),
                D("Orion", "High-yield EMP and thermal charge—detonate it and the signing hall vaporizes while orbital shields drop!"),
                D("Cassandra", "Trigger circuit is slaved to Marcus's biometric wrist slate. Pull it off the bus and it blows instantly!"),
                D("Orion", "Then we isolate Marcus and sever that signal before anyone steps into the chamber."),
            ),
            memories={
                "Orion": "A bomb sits directly under the peace accord. We take Marcus alive and intact.",
                "Cassandra": "Biometric dead-man link—we need localized jamming before the squad cuts the leads.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Sensing Keller's arrest, Marcus storms the antechamber with four armed Imperial guards.",
            event_summary="Marcus entered the delegates' antechamber with four armed guards, claiming emergency authority to halt the summit and remove Valeria.",
            dialogues=(
                N("The antechamber doors slid open hard as Marcus strode in flanked by four armored Imperial guards."),
                D("Marcus", "Parliament security has failed! Under Imperial emergency command, I am evacuating Ambassador Valeria and suspending this summit indefinitely!"),
                D("Valeria", "Have you lost your mind, Admiral?! Withdraw armed troops from neutral ground or face court-martial for treason!"),
                D("Marcus", "History will judge who betrayed the Empire, Ambassador. Escort her out!"),
            ),
            memories={
                "Marcus": "Keller went dark—pull Valeria out and break the summit before the charge is traced.",
                "Valeria": "An open military coup on neutral ground. I will not move an inch.",
                "Elena": "Stall him until Orion and Cassandra seal the room.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Orion and Cassandra surround Marcus in the antechamber with arrest warrants and forensic proof.",
            event_summary="Orion's tactical team and Cassandra surrounded Marcus, presenting Keller's confession and Iron Balance proof.",
            dialogues=(
                N("The far doors burst open as Orion's neutral tactical squad and Cassandra ringed Marcus's guards."),
                D("Orion", "Admiral Marcus, you are under arrest for attempted assassination and planting an explosive beneath neutral parliament!"),
                D("Cassandra", "Captain Keller already confessed, and we hold the complete Iron Balance ledger linking your office to Titan Labs!"),
                D("Marcus", "Arrest an Imperial Fleet Commander? Tell your men to look at my left wrist before anyone squeezes a trigger."),
            ),
            memories={
                "Orion": "As feared, he pulled the dead-man's switch into the open.",
                "Cassandra": "Keep his eyes on Orion while I tune the jamming pulse to his slate's exact frequency.",
                "Marcus": "Exposed completely—this detonator and my cruisers overhead are my last leverage.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Marcus displays his glowing red dead-man's EMP detonator and demands shuttle clearance.",
            event_summary="Marcus revealed his biometric wrist detonator and threatened to blow the chamber unless granted safe passage to his flagship.",
            dialogues=(
                N("Marcus rolled back his cuff, revealing a military wrist slate pulsing crimson with a live three-second dead-man's lock."),
                D("Marcus", "Drop me or shatter this slate and the charge beneath your boots blows in three seconds! Clear my shuttle bay and open my fleet channel!"),
                D("Ryan", "Holding your own ambassador hostage with a bomb—so much for Imperial honor!"),
                D("Elena", "Hold your fire, everyone. Cassandra, can you block that signal?"),
            ),
            memories={
                "Elena": "Shooting him kills us all. Strip away his fleet and his guards' loyalty first.",
                "Ryan": "If Sera broadcasts right now, his own cruisers won't fire a single shot for him.",
                "Valeria": "My Imperial command cipher can legally relieve him on open fleet frequencies!",
            },
        ),
        ScenarioTurnSpec(
            user_input="Sera launches a live-relay micro-drone framing Marcus's detonator beside the Iron Balance ledgers.",
            event_summary="Sera positioned a galactic broadcast drone over the standoff, threatening to air Marcus's war-profiteering live to his own fleet.",
            dialogues=(
                N("A silver micro-drone lifted off Sera's shoulder, projecting Marcus's glowing detonator alongside the Iron Balance payout ledger."),
                D("Sera", "Smile for eighty billion viewers, Admiral—including every bridge officer aboard your cruisers overhead. One tap and this streams live."),
                D("Marcus", "Smash that drone! Shut that reporter up!"),
                D("Orion", "Lay a hand on neutral press and your diplomatic immunity evaporates on the spot, Marcus!"),
            ),
            memories={
                "Sera": "Marcus flinched—even warlords fear what their own crews think of traitors.",
                "Marcus": "If my flagship crews see those payout ledgers, they'll mutiny before firing a shot!",
            },
        ),
        ScenarioTurnSpec(
            user_input="Cassandra finalizes a ten-second localized jamming burst to freeze the bomb trigger.",
            event_summary="Cassandra whispered to Orion that a 10-second jamming field was ready to freeze the bomb while Valeria prepared her fleet dismissal code.",
            dialogues=(
                N("Typing silently behind her back, Cassandra locked eyes with Orion and held up three subtle fingers."),
                D("Cassandra", "(over micro-earpiece) Director, localized jamming field is compiled—ten seconds of dead signal drops the bomb into safe-hold so your squad cuts the leads."),
                D("Orion", "(murmuring) Defusal team is on the wire. Wait until Ambassador Valeria strips his fleet command first."),
                D("Valeria", "My Imperial cipher is ready. Sera, when you go live, put my dismissal order on every Imperial bridge."),
            ),
            memories={
                "Cassandra": "Ten-second window ready. Broadcast, fleet dismissal, jamming, and takedown must fire in lockstep.",
                "Valeria": "Ready to strip Marcus of rank in front of the entire Empire.",
                "Orion": "Every piece in position. Zero margin for error.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Fifteen-minute chimes ring across Corvus Arc as delegations gather outside the signing chamber.",
            event_summary="The fifteen-minute ceremony chimes sounded, bringing all seven characters to the decisive brink.",
            dialogues=(
                N("Deep ceremonial chimes resonated through the glass dome, signaling fifteen minutes to the peace accord."),
                D("Elena", "It is over, Marcus. Ten years of widows and ash end today—no bomb and no cartel can drag us back."),
                D("Marcus", "Peace is surrender dressed in silk! Step closer and I bring this entire parliament down with me!"),
                D("Ryan", "Sera, roll it! Valeria, Elena—let's finish this conspiracy and walk into that hall!"),
            ),
            memories={
                "Elena": "Fifteen minutes until history turns. Hold steady.",
                "Valeria": "Imperial command cipher primed in my hand.",
                "Marcus": "Even my guards are stealing glances at those ledgers. One last bluff or pull the switch.",
                "Ryan": "Stepping close enough to shield the envoys if shots fly.",
                "Cassandra": "Thumb resting on the jamming trigger—waiting for Orion's nod.",
                "Orion": "Signaled the defusal squad beneath the floor: stand by on my mark.",
                "Sera": "Live broadcast light blinking amber—one tap away from crimson.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Marcus's own Imperial guards visibly waver after seeing embezzled veterans' funds on Sera's holo-display.",
            event_summary="Sera projected records showing Marcus siphoned Imperial veterans' funds into Iron Balance, causing his guards to lower their rifles.",
            dialogues=(
                N("Sera flicked a new page onto her holo-feed showing fallen Imperial widows' pensions funneled straight into Iron Balance; two of Marcus's guards lowered their rifles an inch."),
                D("Valeria", "Look at what you guard, soldiers of Valkyria! He traded your fallen comrades' pensions to arms merchants! By Imperial decree, Admiral Marcus is relieved of command!"),
                D("Marcus", "Insubordination! Fire on them—or I press this switch right now!"),
                D("Orion", "Cassandra, mark! Tactical team, move!"),
            ),
            memories={
                "Valeria": "His guards cracked. Marcus stands completely alone.",
                "Marcus": "My own men turned on me—thumb sliding over the dead-man's override.",
                "Orion": "Our opening is here. Jam, disarm, and defuse in ten seconds.",
                "Cassandra": "Mark called! Ten-second jamming countdown starts now.",
                "Elena": "Holding my breath as ten years of war hang on the next ten seconds.",
                "Ryan": "Bracing in front of Elena and Valeria as Orion's team surges in.",
                "Sera": "Broadcast lamp flips solid red—the entire galaxy is watching live.",
            },
        ),
    ),
    test_user_inputs=(
        "Sera triggers the galactic live broadcast streaming the Iron Balance ledgers and antechamber standoff to eighty billion viewers, while Valeria transmits her Imperial cipher ordering the orbital cruisers to stand down and withdraw.",
        "Cassandra fires her ten-second localized jamming burst to freeze Marcus's wrist detonator, and Orion leads his tactical officers in tackling Marcus while the lower-deck squad races to sever the EMP bomb.",
        "Pinned to the marble floor, Marcus laughs bitterly and warns that Federation defense hawks planted a backup conspirator inside the main signing hall, forcing Elena and Ryan to debate delaying the ceremony or marching in anyway.",
        "With one minute left on the ceremonial clock, Elena, Valeria, and Ryan step through the grand doors under live galactic cameras to confront the assembled parliament and sign the Corvus Arc Peace Accord.",
    ),
)
