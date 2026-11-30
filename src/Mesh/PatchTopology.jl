############################################################################################
#                                        Structure                                         #
############################################################################################

struct PatchTopology{manifold_dim}
    num_elements::NTuple{manifold_dim, Int}
    element_to_facets::Matrix{Int}
    facet_to_elements::Vector{Vector{Int}}
    function PatchTopology(num_elements::NTuple{manifold_dim, Int}) where {manifold_dim}
        if any(<(1), num_elements)
            throw(
                ArgumentError(
                    LazyString(
                        "Number of elements must be strictly positive. Got ", num_elements
                    ),
                ),
            )
        end

        mesh = tensor_product_topology(map(_line_topology, num_elements))
        # The `MeshTopology` type depends on the number of elements, so it is only built
        # here and discarded once the facet relations are extracted to avoid the type of
        # `PatchTopology` depending on the number of elements.
        element_to_facets = stack(mesh[manifold_dim + 1, manifold_dim])
        facet_to_elements = mesh[manifold_dim, manifold_dim + 1]

        return new{manifold_dim}(num_elements, element_to_facets, facet_to_elements)
    end
end

function _line_topology(num_elements::Int)
    # MeshTopology requires `Val` :(
    return MeshTopology([(i, i + 1) for i in 1:num_elements], LINE, Val(num_elements))
end

function element_to_facets(topology::PatchTopology, element_id::Int)
    return view(topology.element_to_facets, :, element_id)
end

function facet_to_elements(topology::PatchTopology, facet_id::Int)
    return topology.facet_to_elements[facet_id]
end

############################################################################################
#                                   Neighbouring methods                                   #
############################################################################################

function share_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)
    cart_els = CartesianIndices(topology.num_elements)
    distance = map(abs, Tuple(cart_els[element_id] - cart_els[neighbour_id]))

    return sum(distance) == 1
end

"""
    get_shared_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)

Return the global id of the facet shared by elements `element_id` and `neighbour_id`, or
`nothing` if they share none.
"""
function get_shared_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)
    for facet_id in element_to_facets(topology, element_id)
        # MeshCore might sign the facets, so we use abs here because it doesn't matter
        facet_id = abs(facet_id)
        if neighbour_id in topology.facet_to_elements[facet_id]
            return facet_id
        end
    end

    # STABILITY: This is done to avoid the type-instability of having to return `nothing` if
    # the facet is not found.
    return throw(
        ArgumentError(
            LazyString(
                "Elements `element_id = ",
                element_id,
                "` and `neighbour_id = ",
                neighbour_id,
                "` do not share a facet. ",
                "Call `share_facet` to confirm the elements share a facet first.",
            ),
        ),
    )
end
