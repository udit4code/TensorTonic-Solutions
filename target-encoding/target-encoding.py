def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    # Step 1 : Compute the mean target value for each unique category 
    frequency_map = {}
    for index, category in enumerate(categories):
        if category not in frequency_map:
            frequency_map[category] = {
                "count" : 0,
                "total" : 0,
            }
        frequency_map[category]["count"] += 1
        frequency_map[category]["total"] += targets[index]
    category_mean_map = {}
    for category in frequency_map:
        category_mean_map[category] = frequency_map[category]["total"] / frequency_map[category]["count"]
    # Step 2 : Replace each category with its computed mean
    updated_targets = []
    for index in range(len(targets)):
        category = categories[index]
        category_mean = category_mean_map[category]
        updated_targets.append(category_mean)
    return updated_targets
    