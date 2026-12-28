# ML Learning



##Training set/ Test Set/ ##Cross Validation Set

Pointers:

1.Training error always keeps falling as the polynomial degree x, x², ... x¹⁰ rises, which would mislead you if it were your only measure. The CV(Cross Validaton) error is what reveals when the model has started memorizing.

Degree	Curve shape	Train error	CV error	Diagnosis
1	Straight line	Higher	Higher	Too simple (high bias)
2 to 3	Gentle bend	Low	Lowest	Good fit
10	Wiggles through every training flower	Lowest	Rises	Memorized the training set (high variance)
