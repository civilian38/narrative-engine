"""Scenario Pack 04: The Snowbound Manor Mystery (Gothic Mystery, EN, 7 chars, 14 turns, cutoff=0, 2 inputs)."""

from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
)

N = lambda text: ScenarioDialogueSpec(kind="Narration", content=text)
D = lambda speaker, text: ScenarioDialogueSpec(kind="Dialogue", speaker_name=speaker, content=text)

PACK_04 = ScenarioPack(
    pack_id="04_snowbound_manor_murder",
    title="The Snowbound Manor Mystery",
    genre="Gothic Detective Mystery",
    language="en",
    template_description="A 7-character closed-circle locked-room murder investigation inside a blizzard-isolated mountain estate (cutoff=0 full verbatim history).",
    world_description=(
        "Whitecrest Manor, an alpine estate completely cut off from the valley after a fierce blizzard "
        "collapsed the access bridge. Pharmaceutical magnate Arthur Vance was found poisoned inside his "
        "study—bolted from within—on the very night he planned to rewrite his will. Seven people remain trapped inside."
    ),
    initial_situation=(
        "With telephone lines severed and snow burying the mountain road, Arthur Vance lies dead in his "
        "locked study beside a half-burned draft will. All seven guests and staff harbor motives or secrets."
    ),
    current_situation=(
        "All seven occupants have gathered before the drawing-room hearth. Detective Julian uncovered "
        "a fishing-line locked-room trick near the study transom, a lethal neurotoxin ampoule is missing "
        "from Dr. Bennett's bag, and Lydia's torn will fragment has come to light. After a brief five-second "
        "blackout left the lawyer's briefcase unlatched, everyone braces for the detective's final accusation."
    ),
    user_note=(
        "Write in classic closed-circle detective fiction style. Highlight sharp deductions, alibi contradictions, "
        "chilly gothic atmosphere, and mounting suspicion around the hearth."
    ),
    story_cutoff_index=0,
    pre_cutoff_story_summary=None,
    characters=(
        ScenarioCharacterSpec(
            name="Julian",
            background_description="Former homicide inspector turned private detective, secretly invited to Whitecrest Manor by Arthur Vance after receiving veiled threats.",
            initial_status="Examining the broken brass bolt and study transom to reconstruct the locked-room trick.",
            current_status="Has pieced together the fishing-line mechanism, the missing neurotoxin, and Clara's hidden link to the clinical trial scandal. Ready to spring a trap for the killer.",
        ),
        ScenarioCharacterSpec(
            name="Richard",
            background_description="Arthur's eldest son and vice president of Vance Pharma. Desperate to hide falsified clinical trial records his father recently discovered.",
            initial_status="Nursing a scotch in the drawing room while trading barbs with his sister over the estate.",
            current_status="Panicking because the incriminating clinical trial dossier still sits inside the study safe. Eager to pin the murder on Lydia or Dr. Bennett.",
        ),
        ScenarioCharacterSpec(
            name="Lydia",
            background_description="Arthur's sharp-tongued daughter and gallery director. Deeply in debt and fiercely resentful of her father's controlling nature.",
            initial_status="Hiding the fact that she argued violently with Arthur outside the study an hour before his death.",
            current_status="Cornered after a torn corner of the draft will fell from her coat pocket. Insists her father was alive when she stormed out.",
        ),
        ScenarioCharacterSpec(
            name="Bennett",
            background_description="Arthur's personal physician for fifteen years. Owes his medical license to Arthur burying a past malpractice suit.",
            initial_status="Maintaining clinical composure while examining the body, though his fingers tremble slightly.",
            current_status="Terrified after a neurotoxin ampoule vanished from his locked medical bag. Secretly lent the bag key to Clara earlier that evening and fears speaking up.",
        ),
        ScenarioCharacterSpec(
            name="Sterling",
            background_description="Arthur's meticulous corporate attorney. Holds the only notarized copy of the revised will inside his leather briefcase.",
            initial_status="Keeping his briefcase close while calmly outlining estate procedures.",
            current_status="Just revealed that half the fortune was redirected to a victims' compensation trust and to Clara. On high alert after someone unlatched his briefcase during the blackout.",
        ),
        ScenarioCharacterSpec(
            name="Clara",
            background_description="Arthur's poised personal secretary for three years. Secretly the younger sister of a patient killed in Vance Pharma's buried clinical trial.",
            initial_status="Quietly pouring tea for the shaken family while keeping her expression unreadable.",
            current_status="The true culprit who stole Bennett's toxin and rigged the fishing-line bolt trick, yet remains ice-calm. Caught off guard that Arthur intended to create a victims' fund, and preparing a countermove as Julian closes in.",
        ),
        ScenarioCharacterSpec(
            name="Thomas",
            background_description="Whitecrest Manor's loyal head butler of thirty years. Knows every hidden passage, vent, and creaking stair in the house.",
            initial_status="Tending the drawing-room fire while struggling to preserve order among the guests.",
            current_status="Confided privately to Julian that he glimpsed Clara carrying a damp towel and clear fishing line on the upstairs landing, and now dreads becoming the killer's next target.",
        ),
    ),
    opinions={
        ("Julian", "Richard"): "Arrogance masking sheer panic; whatever sits in that study safe could ruin him.",
        ("Julian", "Lydia"): "A clumsy liar who makes an easy target, yet lacks the cold precision for this trick.",
        ("Julian", "Bennett"): "The poison came from his bag, but his terror reads like a man who was exploited.",
        ("Julian", "Sterling"): "Guarded and calculating, though his notarized will finally blew the motive wide open.",
        ("Julian", "Clara"): "Too composed, too spotless an alibi—and her surname matches the clinical trial victim list.",
        ("Julian", "Thomas"): "Observant and decent. His hallway sighting is the final rivet in the case.",
        ("Richard", "Julian"): "An meddling detective my father hired. He cannot be allowed anywhere near the clinical files.",
        ("Richard", "Lydia"): "Hot-headed enough to tear up the will—an ideal suspect to keep the heat off me.",
        ("Richard", "Bennett"): "Weak and easily bought. If he stays quiet about our trial data, I can protect him.",
        ("Richard", "Sterling"): "Smug lawyer who just announced my father planned to slash my inheritance.",
        ("Richard", "Clara"): "Always assumed she was a quiet clerk, yet her eyes turned chillingly cold tonight.",
        ("Richard", "Thomas"): "An old relic loyal only to my father. Needs to keep his mouth shut.",
        ("Lydia", "Julian"): "Intimidating, yet proving who really poisoned Father is the only way I clear my name.",
        ("Lydia", "Richard"): "Greedy brother who would gladly frame me to keep Vance Pharma.",
        ("Lydia", "Bennett"): "Controlled Father's medications and looks ready to collapse from guilt.",
        ("Lydia", "Sterling"): "Frustratingly secretive, though his disclosure finally explained Richard's panic.",
        ("Lydia", "Clara"): "Always polite, yet learning Father left her part of the estate makes me wonder who she really is.",
        ("Lydia", "Thomas"): "Has known me since childhood and knows I could never murder my own father.",
        ("Bennett", "Julian"): "Sharp enough to see through everyone. Telling him about the lent key may be my only lifeline.",
        ("Bennett", "Richard"): "Dangerous executive who tried to drag me into covering up those trial deaths.",
        ("Bennett", "Lydia"): "Volatile, yes, but she knows nothing about clinical neurotoxins.",
        ("Bennett", "Sterling"): "Knows about my old malpractice cover-up, which keeps me constantly on edge.",
        ("Bennett", "Clara"): "She asked to borrow my bag key for a migraine pill—and just threatened me with my past.",
        ("Bennett", "Thomas"): "An honest old butler. I pray his eyes caught the real thief.",
        ("Sterling", "Julian"): "A first-rate investigator. Sharing the will terms with him was the right call.",
        ("Sterling", "Richard"): "Lost the most under the revised will and has a clear motive to burn it.",
        ("Sterling", "Lydia"): "Furious over the revisions, though poisoning seems out of character.",
        ("Sterling", "Bennett"): "Bound to Arthur by old secrets; Arthur's death frees him from leverage.",
        ("Sterling", "Clara"): "A surprising beneficiary of the revised will—I must know if she learned of it beforehand.",
        ("Sterling", "Thomas"): "Thirty years of impeccable service; I have no reason to doubt him.",
        ("Clara", "Julian"): "The single unplanned variable. He traced the fishing line and just checked the victim roster.",
        ("Clara", "Richard"): "Co-architect of the trial cover-up that killed my brother. Watching him fall is half my revenge.",
        ("Clara", "Lydia"): "Innocent of the murder, though her fight with Arthur bought me precious cover.",
        ("Clara", "Bennett"): "Spineless doctor who handed me the key. My threat shook him, but he might crack.",
        ("Clara", "Sterling"): "Revealing the victims' fund unsettled me more than I expected—and put a spotlight on me.",
        ("Clara", "Thomas"): "Saw me on the second-floor landing. I can tell from his silence he already spoke to Julian.",
        ("Thomas", "Julian"): "The one fair outsider who can bring peace back to this house.",
        ("Thomas", "Richard"): "Cold and ruthless even while his father lived; I have never trusted him.",
        ("Thomas", "Lydia"): "Reckless in anger, yet soft-hearted underneath. She is no poisoner.",
        ("Thomas", "Bennett"): "Usually steady, yet tonight he looks haunted by something he won't say.",
        ("Thomas", "Sterling"): "A principled counsel doing his duty under terrible strain.",
        ("Thomas", "Clara"): "Always seemed gentle, yet the look she gave me after the hallway sighting chilled my bones.",
    },
    prior_turns=(
        ScenarioTurnSpec(
            user_input="The bolted study door is forced open, revealing Arthur Vance dead beside his teacup.",
            event_summary="Julian and Thomas broke open the bolted study door and found Arthur Vance dead from acute neurotoxin.",
            dialogues=(
                N("Julian and Thomas threw their shoulders into the oak door until the interior brass bolt snapped free."),
                D("Lydia", "Father...! No—he was shouting at me barely an hour ago!"),
                D("Bennett", "No pulse... The cyanosis around his lips points to a fast-acting paralytic neurotoxin."),
                D("Julian", "Every window latched from inside, and the door bolted from within. A classic locked room."),
            ),
            memories={
                "Julian": "A staged locked room. Check the bolt, transom, and tea tray before anyone touches anything.",
                "Bennett": "That toxin matches the restricted vial inside my own medical bag.",
                "Lydia": "My bitter final argument with Father just turned me into an obvious suspect.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Thomas reports that the external telephone line was severed deliberately with wire cutters.",
            event_summary="Thomas presented clean-cut telephone wiring from the cellar wall, confirming premeditated isolation.",
            dialogues=(
                N("Pale-faced, Thomas entered the drawing room holding the neatly sheared end of a black cable."),
                D("Thomas", "The blizzard didn't take the phones out, sir. The cellar line was snipped cleanly with cutters."),
                D("Richard", "So no outsider crept up the mountain. The killer is standing right here in this house."),
                D("Sterling", "No plow can clear the ridge for two days. Detective Julian should oversee the scene."),
            ),
            memories={
                "Thomas": "We are trapped with a murderer until the storm breaks.",
                "Richard": "If this was planned, the killer could also target the study safe.",
                "Sterling": "Two days snowed in. Keep the briefcase locked beside me at all times.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Julian retrieves a charred draft will from the hearth and questions everyone's motives.",
            event_summary="Julian pulled a half-burned draft will from the study grate, and Sterling confirmed Arthur planned revisions.",
            dialogues=(
                N("Using brass tongs, Julian lifted a singed sheet of heavy parchment from the study ashes."),
                D("Julian", "Mr. Sterling, Arthur intended to sign a revised will tonight, did he not?"),
                D("Sterling", "He did—restructuring the entire estate. Formal disclosure must wait for proper procedure."),
                D("Richard", "We all know who was drowning in gallery debts. Isn't that right, Lydia?"),
            ),
            memories={
                "Julian": "Sterling is sitting on the real motive. I need what is inside that briefcase.",
                "Richard": "Pointed the room straight at Lydia before anyone asks about Vance Pharma.",
                "Lydia": "Richard is already trying to feed me to the wolves.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Clara serves hot tea and calmly summarizes everyone's alibis around the time of death.",
            event_summary="Clara accounted for her own time in the kitchen save a three-minute upstairs errand, highlighting gaps for Lydia and Bennett.",
            dialogues=(
                N("Without a tremor in her hands, Clara set down the silver tray and consulted a neat pocket notebook."),
                D("Clara", "I brought Mr. Vance his evening tea at nine-thirty, then remained in the kitchen with Thomas."),
                D("Thomas", "That is true—apart from roughly three minutes at nine forty-five when Miss Clara fetched linens upstairs."),
                D("Clara", "Three minutes, yes. Meanwhile both Miss Lydia and Dr. Bennett were unaccounted for between nine-forty and ten."),
            ),
            memories={
                "Clara": "Acknowledging the three-minute errand upfront makes me look candid while redirecting focus.",
                "Thomas": "During those three minutes I saw clear line coiled in her towel on the landing.",
                "Julian": "Clara's timeline is suspiciously tidy. Those three upstairs minutes deserve a closer look.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Julian discovers a snapped strand of clear fishing line snagged in the study door transom.",
            event_summary="Julian pulled a fine nylon fishing-line filament from the study transom hinge, explaining the locked-room trick.",
            dialogues=(
                N("Balanced on a library step-stool, Julian tweezed a glinting thread of nylon from the transom screw."),
                D("Julian", "Your locked room solved: loop fishing line around the brass bolt, pull it shut through the transom crack, and yank the line free."),
                D("Richard", "Meaning anyone standing in the hall could fake a locked room in sixty seconds?"),
                D("Clara", "Remarkable... Though surely fishing tackle could be found in any mountain house."),
            ),
            memories={
                "Julian": "The trick is proven. Whoever handled fishing line tonight is our killer.",
                "Clara": "A stray filament snagged in the screw—unlucky, yet still circumstantial.",
                "Thomas": "Fishing line! That matches exactly what I saw wrapped in Miss Clara's damp towel!",
            },
        ),
        ScenarioTurnSpec(
            user_input="An inspection of Dr. Bennett's medical bag reveals a missing ampoule of paralytic neurotoxin.",
            event_summary="Julian checked Dr. Bennett's medical bag and discovered one neurotoxin ampoule missing from its velvet slot.",
            dialogues=(
                N("Laid open on the drawing-room table, Bennett's leather medical case showed one glaring empty slot beside a red warning label."),
                D("Julian", "Doctor, one ampoule of the exact paralytic compound that killed Arthur is missing."),
                D("Bennett", "Good Lord... It was locked before dinner! Someone had to open my case while I was downstairs!"),
                D("Richard", "Your own bag, your own poison—do you really expect anyone to swallow a burglary story?"),
            ),
            memories={
                "Bennett": "My worst nightmare came true. Lending Clara the key for headache tablets ruined me!",
                "Julian": "Bennett's shock is genuine. Someone else gained brief access to his key.",
                "Richard": "Bennett looks guilty as sin. Keep the spotlight parked right on him.",
            },
        ),
        ScenarioTurnSpec(
            user_input="A torn corner of the burned draft will slips from Lydia's coat pocket onto the carpet.",
            event_summary="Lydia's torn fragment matched the burned draft will, forcing her to admit she fought with Arthur at 9:40.",
            dialogues=(
                N("As Lydia rose angrily to defend herself, a jagged triangle of thick parchment fluttered from her coat pocket."),
                D("Julian", "That tear matches the charred draft from the fireplace down to the ink stroke, Miss Lydia."),
                D("Lydia", "All right! I stormed in at nine-forty, tore up his draft, and threw it at him! But he was furious and very much alive when I left!"),
                D("Sterling", "Which narrows the fatal window cleanly to between nine-forty and ten o'clock."),
            ),
            memories={
                "Lydia": "My secret is out and every eye in the room just hardened against me.",
                "Julian": "Lydia's outburst actually pinpointed the exact fifteen-minute murder window.",
                "Clara": "Lydia leaving at nine-forty puts my nine forty-five upstairs errand dead center in the window.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Julian catches Richard trying to open the concealed safe inside the sealed study.",
            event_summary="Julian caught Richard attempting to raid the study safe for falsified clinical trial files.",
            dialogues=(
                N("A flashlight beam snapped across Richard's hand as he spun the brass dial behind the study bookshelf."),
                D("Julian", "Tampering with a sealed crime scene, Mr. Vance?"),
                D("Richard", "Proprietary company files! If police seize internal memos, Vance Pharma stock collapses overnight!"),
                D("Julian", "Not memos—buried clinical trial fatality reports. That is why your father summoned me here."),
            ),
            memories={
                "Richard": "The detective already knows about the trial cover-up. I am completely exposed.",
                "Julian": "Richard's motive is confirmed, yet did he have access to Bennett's medical bag?",
            },
        ),
        ScenarioTurnSpec(
            user_input="Dr. Bennett corners Clara in the hallway about lending her his medical bag key.",
            event_summary="Bennett privately confronted Clara over borrowing his medical bag key, but Clara silenced him by referencing his malpractice cover-up.",
            dialogues=(
                N("Beneath the dim stair landing, Bennett caught Clara's wrist, his voice cracking to a whisper."),
                D("Bennett", "Clara—at eight o'clock you borrowed my bag key for migraine pills! Did you take that neurotoxin?!"),
                D("Clara", "Calm down, Doctor. I took two aspirin and returned your key. Accuse me without proof and the police will start by examining your buried malpractice file."),
                D("Bennett", "...How on earth do you know about that?"),
            ),
            memories={
                "Bennett": "She knows my deepest secret and didn't hesitate to blackmail me. She is the killer!",
                "Clara": "Bennett flinched right on cue, though his nerves may still break under Julian's gaze.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Sterling finally discloses the primary beneficiaries of Arthur Vance's revised will.",
            event_summary="Sterling announced that the revised will slashed Richard's share and left half the estate to a victims' fund and Clara.",
            dialogues=(
                N("Returning to the hearth, Sterling unlocked his briefcase and lifted out the embossed notarized copy."),
                D("Sterling", "To end further speculation: Arthur cut Richard's share drastically and left half his estate to establish a clinical trial victims' compensation fund—with a sizable bequest to Miss Clara."),
                D("Lydia", "Wait—he left money to Clara? And a victims' fund? Since when did Father care about guilt?!"),
                D("Clara", "I... had no idea Mr. Vance wrote any such provision. This is the first I am hearing of it."),
            ),
            memories={
                "Sterling": "Richard went white as snow, while Clara showed the first crack in her composure.",
                "Clara": "A victims' compensation fund...? Arthur actually tried to make amends for my brother? That changes nothing—or does it?",
                "Richard": "Father was going to hand half the company to a victims' fund and bury me in prison.",
                "Julian": "A victims' fund paired with a personal bequest to Clara—the link is staring right at us.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Thomas quietly tells Julian what he witnessed on the second-floor landing at 9:45.",
            event_summary="Thomas confided to Julian that he saw Clara descending from the upstairs corridor at 9:45 carrying a wet towel wrapped around clear line.",
            dialogues=(
                N("While stacking firewood near the hearth, Thomas leaned close to Julian and spoke barely above the crackle of logs."),
                D("Thomas", "Detective... at nine forty-five I passed Miss Clara on the upper landing. Clear fishing line was coiled inside the wet towel she carried."),
                D("Julian", "Are you certain, Thomas? Then the rest of the line is likely melted in the cellar furnace or hidden nearby."),
                D("Thomas", "Yes, sir... and when our eyes met afterward, I have never seen a colder stare."),
            ),
            memories={
                "Thomas": "I finally told the detective. Now I just pray we all survive the night.",
                "Julian": "Every piece fits now. All that remains is verifying Clara's identity on the victim roster.",
            },
        ),
        ScenarioTurnSpec(
            user_input="Julian cross-references Arthur's invitation packet against the clinical trial fatality list.",
            event_summary="Julian matched Clara's background notes to a deceased clinical trial participant, exposing her hidden family tie.",
            dialogues=(
                N("Julian pulled Arthur's sealed invitation dossier from his coat and set the fatality roster beside Clara's staff record."),
                D("Julian", "Daniel Hale—died three years ago in Vance Pharma's phase-two trial. Surviving next of kin: younger sister, Clara."),
                N("Across the room, Clara's hand paused a fraction of a second over the silver teapot before smoothly resuming."),
            ),
            memories={
                "Julian": "Complete motive, means, and opportunity. Clara waited three years for tonight.",
                "Clara": "He matched my brother's file. My cover is gone—time for the final move.",
            },
        ),
        ScenarioTurnSpec(
            user_input="The manor plunges into total darkness for five seconds before backup generators kick on.",
            event_summary="A five-second blackout hit the manor, after which Sterling discovered his briefcase latches popped open.",
            dialogues=(
                N("Lightning cracked over the ridge and every lamp died; five seconds later the cellar generator roared and dim bulbs flickered back."),
                D("Sterling", "Someone touched my briefcase in the dark! Both latches are popped open!"),
                D("Lydia", "Don't move, any of you! Who was creeping around in the black?!"),
                D("Bennett", "Enough! Detective Julian, I cannot stay quiet anymore—the person who borrowed my medical bag key tonight was—"),
            ),
            memories={
                "Bennett": "If I stay silent another minute, I will be next. I am telling everything.",
                "Sterling": "Someone tried to snatch the notarized will during the blackout.",
                "Clara": "Bennett is cracking. I need to stay ice-cold and turn the room on Richard.",
                "Lydia": "First a murder, now a blackout—my nerves are completely shot.",
            },
        ),
        ScenarioTurnSpec(
            user_input="All seven occupants face each other by the hearth as Julian prepares to unmask the killer.",
            event_summary="With all seven trapped by the hearth and Bennett ready to speak, Julian stepped forward to lay out the full case.",
            dialogues=(
                N("Firelight flickered across seven taut faces while sleet rattled fiercely against the tall gothic panes."),
                D("Julian", "Every piece is on the table: the fishing-line transom trick, the missing neurotoxin, and a three-year-old clinical trial tragedy."),
                D("Richard", "Watch your tongue, Detective! Throwing wild theories around without hard proof is slander!"),
                D("Clara", "Please, go ahead, Detective Julian. I would love to hear what proof you think connects me to Mr. Vance's death."),
            ),
            memories={
                "Julian": "Clara chose to challenge me head-on. Time to bring Bennett's confession, Thomas's sighting, and Daniel Hale's file together.",
                "Clara": "Let him show his hand. Even now, learning Arthur planned a victims' fund stings more than I want to admit.",
                "Bennett": "I am ready to testify about the key the moment the detective calls on me.",
                "Richard": "If Clara is a trial victim's sister, I was next on her list all along!",
                "Lydia": "Wait—Clara? Quiet, composed Clara is the one Julian is staring at?",
                "Sterling": "A tragic truth is about to break. Keep the will safely in hand.",
                "Thomas": "Miss Clara's expression turned to carved stone. Watch her hands closely.",
            },
        ),
    ),
    test_user_inputs=(
        "Dr. Bennett bursts out that he lent his medical bag key to Clara at eight o'clock, and Thomas confirms he saw her carrying fishing line wrapped in a towel on the upstairs landing at 9:45.",
        "Julian holds up the clinical trial fatality list revealing Clara's relationship to Daniel Hale, then points out the bitter irony that Arthur was revising his will to fund compensation for the victims.",
    ),
)
