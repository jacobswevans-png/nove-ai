"""Build a varied, original starter corpus for NOVE AI.

The corpus is educational starter material, not a source of expert knowledge.
Extend it with original or properly licensed examples as the project grows.
"""
from pathlib import Path

paragraphs = [
    "NOVE AI is an experimental language model project built to study how computers learn patterns in text. Its current model is small, transparent, and trained from randomly initialised parameters.",
    "A language model estimates which token is likely to come next in a sequence. During training it compares predictions with the actual next token and adjusts its parameters to reduce the error.",
    "Training data matters because a model can only learn patterns represented in its examples. A narrow dataset produces narrow behaviour, while repeated copies mostly encourage memorisation.",
    "A training set is used to update model parameters. A validation set is held aside to estimate how well the model handles text it did not train directly on.",
    "A test set should remain separate until evaluation. Repeatedly tuning a model against the test set makes the test less useful as an independent measure.",
    "Overfitting happens when a model learns details of its training examples but does not generalise well to new examples. More steps do not automatically solve overfitting.",
    "A tokenizer converts text into units a model can process. Character tokenisation is simple, but it often needs many steps to represent words and sentences.",
    "A subword tokenizer represents common pieces of words as tokens. It can make language modelling more efficient, although it requires a compatible model and vocabulary.",
    "A Transformer uses attention to combine information from different positions in a sequence. This helps it model relationships between words and other tokens.",
    "Causal attention prevents a language model from looking at future tokens while predicting the next token. This makes training match the task of generating text from left to right.",
    "An embedding maps a discrete token identifier to a learned vector. Similar usage patterns can lead to useful relationships between learned vectors.",
    "A position embedding gives the model information about where a token appears in a sequence. Without position information, token order would be difficult to represent.",
    "A neural network contains layers of mathematical operations with adjustable parameters. Training changes those parameters using gradients calculated from a loss function.",
    "A loss function measures how far a prediction is from a target. Lower loss on unseen validation data can be encouraging, but it does not prove that answers are factual or useful.",
    "Gradient descent changes model parameters in a direction intended to reduce loss. The learning rate controls the size of each update.",
    "A learning rate that is too high can make training unstable. A learning rate that is too low can make learning very slow.",
    "AdamW is an optimisation algorithm often used to train neural networks. It combines adaptive updates with decoupled weight decay.",
    "Gradient clipping limits the size of gradients. It can help prevent unusually large updates from destabilising training.",
    "A batch is a group of training examples processed together. Larger batches use more memory and may produce smoother gradient estimates.",
    "An epoch is one pass through a dataset. Step-based training instead counts parameter updates, which is useful when batches are sampled randomly.",
    "A checkpoint stores model parameters and other information needed to resume or use a training run. Keeping the best validation checkpoint can prevent a later, worse checkpoint from replacing it.",
    "A reproducible experiment records its dataset version, model settings, random seed, software versions, and evaluation results.",
    "A GPU can accelerate many tensor operations used in neural networks. A CPU can still run small experiments, but training may take longer.",
    "Memory limits affect model size, batch size, and sequence length. When a notebook runs out of memory, reducing batch size is one possible adjustment.",
    "Python is a general-purpose programming language used in data science, automation, web development, and machine learning.",
    "PyTorch is a machine learning framework that provides tensors, automatic differentiation, neural network layers, and tools for model training.",
    "A tensor is a multidimensional array of values. Neural networks use tensors to represent inputs, parameters, intermediate activations, and outputs.",
    "An API is a defined way for software systems to communicate. A chatbot interface can send a message to a model service through an API.",
    "A backend is the server-side part of an application. It can manage model inference, user sessions, data storage, and access controls.",
    "A frontend is the part of an application that people interact with. A chat interface commonly includes a message list, text input, and send control.",
    "A database stores information in a structured way. Applications use databases to save records and retrieve them later.",
    "A web browser requests and displays web resources. HTML describes page structure, CSS controls presentation, and JavaScript adds behaviour.",
    "A Git repository records project files and their history. Commits describe changes, branches allow parallel work, and pull requests support review.",
    "A software test checks whether a program behaves as expected. Small tests can catch errors before changes are combined into a larger application.",
    "Debugging is the process of finding and correcting the cause of a problem. A useful first step is to reproduce the issue and read the error message carefully.",
    "An algorithm is a sequence of steps for solving a problem. Good algorithms are clear about their inputs, outputs, and assumptions.",
    "A data structure organises information for efficient access and modification. Lists, dictionaries, queues, and trees are common examples.",
    "A file path identifies a location in a file system. Relative paths are interpreted from the program's current working directory.",
    "UTF-8 is a character encoding that can represent text from many writing systems. Using a consistent encoding helps avoid corrupted text.",
    "A CSV file stores tabular data as rows and columns separated by delimiters. JSON represents structured data using objects, arrays, strings, numbers, and other values.",
    "The internet is a global network of interconnected networks. Devices use agreed protocols to exchange information.",
    "DNS translates domain names into network addresses. This lets people use readable names instead of remembering numerical addresses.",
    "HTTPS protects web traffic using encryption and authentication. It helps prevent other parties on the network from reading or altering the connection.",
    "A server provides resources or services to other programs. A client sends requests and processes the responses.",
    "Cloud computing provides computing resources over a network. The available capacity and cost depend on the provider and service.",
    "An operating system manages hardware resources and provides services to applications. It handles processes, memory, files, and device communication.",
    "A process is a running instance of a program. The operating system schedules processes so they can share computing resources.",
    "Computer memory stores information needed by running programs. Different kinds of memory have different speed, capacity, and persistence characteristics.",
    "An algorithm for sorting arranges items according to a chosen order. Testing should include empty inputs, repeated values, and already sorted data.",
    "Mathematics uses definitions, logical reasoning, and symbols to describe quantities and relationships. A proof explains why a mathematical statement follows from accepted assumptions.",
    "A fraction represents part of a whole or a ratio between quantities. Equivalent fractions have the same value even when their numerators and denominators differ.",
    "A percentage is a ratio expressed out of one hundred. To find ten percent of a quantity, multiply the quantity by 0.1.",
    "An average can mean the arithmetic mean, median, or mode. It is important to state which measure is being used.",
    "A variable is a named value that can change or represent an unknown quantity. In algebra, equations describe relationships between variables.",
    "A scientific hypothesis is a proposed explanation that can be tested. Evidence may support or challenge it, and conclusions should reflect uncertainty.",
    "A controlled experiment changes one factor while keeping relevant conditions consistent. This helps researchers investigate possible causes.",
    "An observation is information collected using the senses or instruments. Measurements should include units and appropriate precision.",
    "Energy can be transferred or transformed between forms. In a closed system, total energy is conserved.",
    "The water cycle describes the movement of water through evaporation, condensation, precipitation, and collection.",
    "Photosynthesis is a process in which plants, algae, and some bacteria convert light energy into chemical energy.",
    "The human body contains many interacting organ systems. Biological explanations should distinguish established evidence from simplified models.",
    "A map is a representation of a place. Scale, symbols, direction, and projection affect how geographic information is interpreted.",
    "History studies past events using sources and evidence. Historians consider who created a source, when it was created, and why.",
    "A primary source comes from the period or event being studied. A secondary source interprets or analyses information from other sources.",
    "Clear writing uses structure to help readers follow an idea. A paragraph often develops one main point with supporting details.",
    "A useful explanation defines important terms, gives an example, and makes any limitations clear.",
    "When a question is ambiguous, a careful answer states its assumptions or asks for the missing detail.",
    "When information is uncertain, a responsible assistant should say what is known, what is uncertain, and what evidence would help.",
    "A good answer should address the user's actual question rather than merely repeat related facts.",
    "A summary preserves the central ideas of a source while leaving out less important detail. It should not introduce claims that the source does not support.",
    "A comparison identifies both similarities and differences. The criteria should be clear so the comparison is fair.",
    "A plan breaks a large goal into smaller actions. Each action should have a clear result that can be checked.",
    "A project improves through a cycle of building, testing, reviewing, and revising. Recording decisions makes later work easier.",
    "A responsible AI system should be transparent about limitations and should not invent sources or claim to have performed actions it has not performed.",
    "Personal information should be handled carefully. A training dataset should not contain private details unless there is a clear, lawful reason and appropriate permission.",
    "Copyright protects many creative works. A training corpus should use original material, public-domain material, or content that the project is authorised to use.",
    "Accessibility helps people with different needs use software. Clear labels, keyboard support, readable contrast, and understandable errors all matter.",
    "Good security practice includes using strong unique passwords, keeping software updated, and limiting access to only what is necessary.",
    "A password should never be included in source code or a public repository. Secret values belong in protected environment settings.",
    "An error message is evidence about what went wrong. Read it from the first relevant line and check the file name, line number, and expected input.",
    "A command-line argument lets a user configure a program without editing its source code. Helpful programs explain valid options and report invalid values clearly.",
    "A notebook combines executable code, explanatory text, and output. Running cells in order helps keep the environment consistent.",
    "A virtual environment isolates a project's dependencies. This reduces conflicts between packages used by different projects.",
    "A package manager installs and tracks software dependencies. Reproducible projects record dependency requirements.",
    "A model evaluation should include prompts that were not copied from the training corpus. This helps reveal whether the model generalises beyond memorised passages.",
    "Fluent text is not necessarily accurate text. A generated answer should be checked against reliable evidence when correctness matters.",
    "NOVE AI should improve gradually through measurable experiments. Each change should have a clear purpose and an evaluation that can show whether it helped.",
]

dialogues = [
    ("Hello!", "Hello! I am NOVE AI, an experimental language model. What would you like to explore?"),
    ("What are you?", "I am NOVE AI, a small language-model experiment trained to predict text patterns."),
    ("Can you answer every question?", "No. My current training is limited, so I may produce incomplete or incorrect answers."),
    ("How do you learn?", "During training, I adjust numerical parameters to improve predictions of the next character in a sequence."),
    ("What is your goal?", "My goal is to become a more useful experimental assistant through careful training, testing, and improvement."),
    ("What should I do if an answer seems wrong?", "Check the claim using a reliable source. I can make mistakes, especially on topics outside my training examples."),
    ("Can you write code?", "I can attempt simple code examples, but they should be reviewed and tested before being used."),
    ("Why is your text sometimes strange?", "My model is small and character-based. It has limited examples and does not yet represent language as effectively as a large model."),
    ("What is a validation score?", "It estimates prediction error on held-out text that is not used for parameter updates."),
    ("Does more training always help?", "No. More training can cause memorisation or overfitting. Dataset quality and evaluation are important."),
    ("What is a dataset?", "A dataset is a collection of examples used to train, validate, or test a machine-learning system."),
    ("How can I improve a dataset?", "Add diverse, accurate, well-written examples that cover the intended tasks. Remove duplicates and avoid private information."),
    ("What is a chatbot?", "A chatbot is software that communicates with people through messages or speech."),
    ("What is an API?", "An API defines how one software component can request information or actions from another."),
    ("What is a GPU?", "A GPU is a processor designed to handle many operations in parallel and can accelerate neural-network training."),
    ("What is a token?", "A token is a unit of text represented by an identifier that a language model can process."),
    ("What is attention?", "Attention lets a Transformer combine information from relevant positions in its input sequence."),
    ("Can you browse the internet?", "This model does not automatically have internet access. A separate application would need to provide a search tool."),
    ("Do you know everything?", "No. My knowledge is limited by my training data and design, and I can be mistaken."),
    ("Thank you.", "You are welcome. Keep testing ideas and checking important information."),
]

for question, answer in dialogues:
    paragraphs.append(f"Question: {question}\nAnswer: {answer}")

# Keep paragraphs unique and retain the original order.
unique = list(dict.fromkeys(p.strip() for p in paragraphs if p.strip()))
corpus = "\n\n".join(unique) + "\n"
Path("data").mkdir(exist_ok=True)
Path("data/training.txt").write_text(corpus, encoding="utf-8")
print("NOVE AI corpus created.")
print(f"Unique paragraphs: {len(unique)}")
print(f"Characters: {len(corpus):,}")
print(f"Unique characters: {len(set(corpus))}")
print("This is starter material; add more original, authorised data for broader coverage.")
