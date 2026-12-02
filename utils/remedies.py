
"""
Disease-specific care and management recommendations
for all 21 classes in the trained Plant Disease Detection model.
"""

REMEDIES = {

    # APPLE
    "Apple___Apple_scab": (
        "SYMPTOMS\n"
        "• Olive-green to dark scabby spots on leaves and fruit.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove heavily infected fallen leaves.\n"
        "• Prune affected areas where practical.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Improve airflow by pruning dense branches.\n"
        "• Choose apple varieties resistant to scab.\n"
        "• Use locally registered fungicides when necessary, "
        "following label directions."
    ),

    "Apple___Cedar_apple_rust": (
        "SYMPTOMS\n"
        "• Bright orange or yellow spots on apple leaves.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely affected leaves where practical.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Improve airflow around the tree.\n"
        "• Remove nearby infected juniper hosts where appropriate.\n"
        "• Consider resistant apple varieties and locally recommended "
        "fungicide management."
    ),

    # CORN
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "SYMPTOMS\n"
        "• Long rectangular gray or tan lesions between leaf veins.\n\n"
        "IMMEDIATE ACTION\n"
        "• Monitor affected leaves and remove volunteer maize plants.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Grow resistant maize hybrids.\n"
        "• Rotate with non-host crops.\n"
        "• Manage crop residue through appropriate field practices.\n"
        "• Consult local agricultural guidance about fungicides."
    ),

    "Corn_(maize)___Common_rust_": (
        "SYMPTOMS\n"
        "• Reddish-brown raised pustules on both leaf surfaces.\n\n"
        "IMMEDIATE ACTION\n"
        "• Monitor disease development, especially during humid weather.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Plant rust-resistant maize hybrids.\n"
        "• Maintain appropriate crop spacing.\n"
        "• Seek local advice about fungicide use if infection is severe."
    ),

    "Corn_(maize)___Northern_Leaf_Blight": (
        "SYMPTOMS\n"
        "• Long cigar-shaped gray-green or brown leaf lesions.\n\n"
        "IMMEDIATE ACTION\n"
        "• Monitor affected plants and field spread.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Use resistant maize hybrids.\n"
        "• Rotate crops with non-host plants.\n"
        "• Manage infected crop residue.\n"
        "• Follow local recommendations for fungicide management."
    ),

    # GRAPE
    "Grape___Black_rot": (
        "SYMPTOMS\n"
        "• Brown leaf spots and shriveled, dark mummified berries.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove and dispose of infected berries and clusters.\n"
        "• Remove mummified fruit from vines.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Prune vines to improve airflow.\n"
        "• Keep the vineyard free from infected plant debris.\n"
        "• Follow locally recommended fungicide schedules."
    ),

    # PEPPER
    "Pepper__bell___Bacterial_spot": (
        "SYMPTOMS\n"
        "• Small water-soaked spots that may become dark and rough.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely infected plant material.\n"
        "• Avoid touching plants when foliage is wet.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Use certified disease-free seeds and healthy seedlings.\n"
        "• Avoid overhead irrigation.\n"
        "• Rotate crops and sanitize gardening tools.\n"
        "• Ask a local agricultural expert about registered bacterial "
        "disease management products."
    ),

    "Pepper__bell___healthy": (
        "PLANT STATUS\n"
        "• No disease symptoms identified by the model.\n\n"
        "CARE RECOMMENDATIONS\n"
        "• Maintain balanced watering and nutrition.\n"
        "• Provide adequate sunlight and airflow.\n"
        "• Inspect leaves regularly for early symptoms."
    ),

    # POTATO
    "Potato___Early_blight": (
        "SYMPTOMS\n"
        "• Brown leaf spots, often with concentric rings.\n"
        "• Yellowing around infected areas.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely affected leaves where practical.\n"
        "• Dispose of infected plant debris safely.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Avoid overhead watering.\n"
        "• Maintain adequate plant spacing.\n"
        "• Rotate crops and use healthy seed tubers.\n"
        "• Use locally registered fungicides according to their labels."
    ),

    "Potato___Late_blight": (
        "SYMPTOMS\n"
        "• Dark, water-soaked leaf patches that spread rapidly.\n"
        "• White fungal-like growth may appear under humid conditions.\n\n"
        "IMMEDIATE ACTION\n"
        "• Isolate and remove severely infected plant material.\n"
        "• Prevent movement of infected foliage between fields.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Use certified healthy seed tubers.\n"
        "• Avoid prolonged leaf wetness.\n"
        "• Monitor crops frequently during cool, wet weather.\n"
        "• Seek urgent local agricultural advice about registered "
        "late-blight control products."
    ),

    "Potato___healthy": (
        "PLANT STATUS\n"
        "• No disease symptoms identified by the model.\n\n"
        "CARE RECOMMENDATIONS\n"
        "• Maintain consistent soil moisture.\n"
        "• Use healthy seed tubers.\n"
        "• Monitor foliage and maintain proper field hygiene."
    ),

    # TOMATO
    "Tomato_Bacterial_spot": (
        "SYMPTOMS\n"
        "• Small dark, water-soaked spots on leaves and fruit.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely affected plant material.\n"
        "• Avoid handling plants while wet.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Use disease-free seeds and seedlings.\n"
        "• Avoid overhead watering.\n"
        "• Rotate crops and sanitize tools.\n"
        "• Consult local agricultural guidance for bacterial spot control."
    ),

    "Tomato_Early_blight": (
        "SYMPTOMS\n"
        "• Brown circular leaf spots with concentric rings.\n"
        "• Yellowing around infected areas.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove heavily infected lower leaves.\n"
        "• Dispose of infected plant debris safely.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Water near the soil rather than over foliage.\n"
        "• Maintain spacing and good airflow.\n"
        "• Apply mulch to reduce soil splash.\n"
        "• Rotate crops and use locally registered fungicides "
        "when recommended."
    ),

    "Tomato_Late_blight": (
        "SYMPTOMS\n"
        "• Irregular dark water-soaked patches on leaves.\n"
        "• White growth may develop underneath leaves in humid weather.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove and safely dispose of infected plant material.\n"
        "• Monitor nearby plants for rapid disease spread.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Avoid overhead irrigation.\n"
        "• Improve airflow and avoid overcrowding.\n"
        "• Do not compost heavily infected material.\n"
        "• Seek local advice promptly about late-blight management."
    ),

    "Tomato_Leaf_Mold": (
        "SYMPTOMS\n"
        "• Yellow patches on upper leaf surfaces.\n"
        "• Olive-green or gray mold underneath leaves.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove heavily infected leaves.\n"
        "• Improve ventilation around plants.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Reduce excessive humidity.\n"
        "• Avoid wetting foliage during watering.\n"
        "• Maintain proper plant spacing.\n"
        "• Use resistant varieties where available."
    ),

    "Tomato_Septoria_leaf_spot": (
        "SYMPTOMS\n"
        "• Numerous small circular spots with gray centers.\n"
        "• Tiny dark dots may appear inside lesions.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove infected lower leaves.\n"
        "• Dispose of affected plant material.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Apply mulch to prevent soil splash.\n"
        "• Avoid overhead irrigation.\n"
        "• Rotate crops and maintain airflow.\n"
        "• Follow local fungicide recommendations."
    ),

    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "SYMPTOMS\n"
        "• Fine webbing and tiny pale spots on leaves.\n"
        "• Leaves may turn yellow or bronze.\n\n"
        "IMMEDIATE ACTION\n"
        "• Inspect the undersides of leaves.\n"
        "• Wash mites from leaves with a controlled water spray.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Reduce plant water stress.\n"
        "• Protect natural predatory insects.\n"
        "• Use an appropriate locally registered miticide if needed, "
        "following its label."
    ),

    "Tomato__Target_Spot": (
        "SYMPTOMS\n"
        "• Brown circular lesions with target-like patterns.\n"
        "• Spots may develop on leaves and fruit.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely affected leaves.\n"
        "• Dispose of infected plant debris.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Improve air circulation.\n"
        "• Avoid overhead watering.\n"
        "• Rotate crops and monitor disease spread.\n"
        "• Follow local fungicide recommendations."
    ),

    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "SYMPTOMS\n"
        "• Yellowing and upward curling of leaves.\n"
        "• Stunted growth and reduced fruit production.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove severely infected plants to reduce virus sources.\n"
        "• Inspect plants for whiteflies, which spread the virus.\n\n"
        "TREATMENT & PREVENTION\n"
        "• Use resistant tomato varieties where available.\n"
        "• Manage whiteflies using locally recommended integrated "
        "pest management methods.\n"
        "• Remove infected crop residues and nearby host weeds."
    ),

    "Tomato__Tomato_mosaic_virus": (
        "SYMPTOMS\n"
        "• Light and dark green mosaic patterns on leaves.\n"
        "• Leaves may become distorted and growth stunted.\n\n"
        "IMMEDIATE ACTION\n"
        "• Remove and safely dispose of infected plants.\n"
        "• Avoid handling healthy plants after infected plants.\n\n"
        "TREATMENT & PREVENTION\n"
        "• There is no curative treatment for infected plants.\n"
        "• Use certified virus-free seeds and healthy seedlings.\n"
        "• Disinfect tools and wash hands between plants.\n"
        "• Remove infected plant debris and control host weeds."
    ),

    "Tomato_healthy": (
        "PLANT STATUS\n"
        "• No disease symptoms identified by the model.\n\n"
        "CARE RECOMMENDATIONS\n"
        "• Maintain regular watering and balanced nutrition.\n"
        "• Provide adequate sunlight and airflow.\n"
        "• Inspect leaves regularly for early disease symptoms."
    ),
}


def get_remedy(class_name):
    """Return management recommendations for a predicted class."""
    return REMEDIES.get(
        class_name,
        "No specific management guidance is available for this class. "
        "Consult a local agricultural extension service."
    )
